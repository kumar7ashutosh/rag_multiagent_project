from src.state.rag_state import RAGState

class RAGNodes:
    
    def __init__(self,retriever,llm):
        self.retriever=retriever
        self.llm=llm
        
    def retrieve_docs(self,state:RAGState)->RAGState:
        docs = self.retriever.invoke(state["question"])

        return {
            "question": state["question"],
            "retrieved_docs": docs,
            "answer": state.get("answer", "")
        }
    
    def generate_answer(self,state:RAGState)->RAGState:
        context = "\n\n".join(
        [doc.page_content for doc in state["retrieved_docs"]]
    )

        prompt = f"""Answer the question based on the context.

    Context:
    {context}

    Question: {state["question"]}
    """

        response = self.llm.invoke(prompt)

        return {
            "question": state["question"],
            "retrieved_docs": state["retrieved_docs"],
            "answer": response.content
        }