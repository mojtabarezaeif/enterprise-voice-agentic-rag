import torch
import gc
from typing import TypedDict, List
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from langgraph.graph import StateGraph, END
from src.rag.hybrid_retriever import HybridRetrieverEngine


class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[str]
    generation: str
    retry_count: int
    is_grounded: str


class LocalQwenLLM:
    """Wrapper for Qwen2.5-3B-Instruct (4-bit on GPU, optimized for T4 memory)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
        # Clear CUDA cache before loading
        torch.cuda.empty_cache()
        gc.collect()

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map={"": 0},
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                device_map="cpu",
            )

    def invoke(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 350) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
            )
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


class AgenticRAGPipeline:
    """
    Self-Corrective Agentic RAG built with LangGraph.
    Includes retrieval grading, query rewriting, and hallucination verification.
    """

    def __init__(self):
        self.retriever = HybridRetrieverEngine()
        self.retriever.build_index()
        self.llm = LocalQwenLLM()
        self.app = self._build_graph()

    def _retrieve_node(self, state: AgentState) -> AgentState:
        query = state.get("rewritten_question") or state["question"]
        docs = self.retriever.retrieve(query)
        state["documents"] = [doc.page_content for doc in docs]
        return state

    def _grade_documents_node(self, state: AgentState) -> AgentState:
        question = state["question"]
        docs_text = "\n---\n".join(state["documents"])
        system_prompt = (
            "You are a strict relevance grader. Assess whether the retrieved documents contain "
            "information relevant to answering the user's question. Reply ONLY with 'YES' or 'NO'."
        )
        user_prompt = f"Question: {question}\n\nRetrieved Documents:\n{docs_text}"
        grade = self.llm.invoke(system_prompt, user_prompt, max_new_tokens=10).upper()

        if "NO" in grade and state.get("retry_count", 0) < 1:
            state["documents"] = []
        return state

    def _rewrite_query_node(self, state: AgentState) -> AgentState:
        question = state["question"]
        system_prompt = (
            "You are a query optimizer. Rewrite the user's question into a clearer, "
            "keyword-rich search query in the same language to improve document retrieval. "
            "Output ONLY the rewritten query."
        )
        rewritten = self.llm.invoke(system_prompt, question, max_new_tokens=60)
        state["rewritten_question"] = rewritten
        state["retry_count"] = state.get("retry_count", 0) + 1
        return state

    def _generate_node(self, state: AgentState) -> AgentState:
        question = state["question"]
        context = "\n\n".join(state["documents"])
        system_prompt = (
            "You are a helpful, concise enterprise AI assistant. Answer the user's question strictly "
            "based on the provided context. Respond in the exact same language as the user's question "
            "(Persian or English). Keep your answer clear and natural for voice synthesis. "
            "If the answer is not in the context, state that you do not have that information."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        answer = self.llm.invoke(system_prompt, user_prompt, max_new_tokens=300)
        state["generation"] = answer
        return state

    def _hallucination_check_node(self, state: AgentState) -> AgentState:
        context = "\n\n".join(state["documents"])
        generation = state["generation"]
        system_prompt = (
            "You are a hallucination auditor. Verify if the generated answer is completely supported "
            "by the provided facts without fabricating details. Reply ONLY with 'SUPPORTED' or 'UNSUPPORTED'."
        )
        user_prompt = f"Facts:\n{context}\n\nGenerated Answer:\n{generation}"
        verdict = self.llm.invoke(system_prompt, user_prompt, max_new_tokens=10).upper()
        state["is_grounded"] = "YES" if "SUPPORTED" in verdict and "UNSUPPORTED" not in verdict else "NO"
        return state

    def _decide_after_grading(self, state: AgentState) -> str:
        if not state["documents"]:
            return "rewrite"
        return "generate"

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("grade_documents", self._grade_documents_node)
        workflow.add_node("rewrite_query", self._rewrite_query_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("hallucination_check", self._hallucination_check_node)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self._decide_after_grading,
            {
                "rewrite": "rewrite_query",
                "generate": "generate",
            },
        )
        workflow.add_edge("rewrite_query", "retrieve")
        workflow.add_edge("generate", "hallucination_check")
        workflow.add_edge("hallucination_check", END)

        return workflow.compile()

    def run(self, question: str) -> dict:
        initial_state = {
            "question": question,
            "rewritten_question": "",
            "documents": [],
            "generation": "",
            "retry_count": 0,
            "is_grounded": "UNKNOWN",
        }
        result = self.app.invoke(initial_state)
        return {
            "question": question,
            "answer": result["generation"],
            "grounded": result["is_grounded"],
            "retries": result["retry_count"],
        }
