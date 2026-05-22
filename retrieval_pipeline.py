from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

persistant_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

model = ChatOllama(model="gemma4:e2b", temperature=0.2)

db = Chroma(
    persist_directory=persistant_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# query = "Tell me about the car named Tesla"

# retriever = db.as_retriever(search_kwargs={"k": 5})

# relevant_docs = retriever.invoke(query)

#for debugging only
# print("showing the results: \n")
# for i, doc in enumerate(relevant_docs, 1):
#     print(f"Document {i}:\n{doc.page_content}\n")


chat_history = []

# vibe coded this part :P
def format_chat_history(history, max_messages=12):
    if not history:
        return "No previous conversation available."

    recent_messages = history[-max_messages:]
    lines = []
    for message in recent_messages:
        if isinstance(message, HumanMessage):
            lines.append(f"User: {message.content}")
        elif isinstance(message, AIMessage):
            lines.append(f"Assistant: {message.content}")

    return "\n".join(lines) if lines else "No previous conversation available."

def ask_questions(user_question):
    #print(f"User: {user_question}")

    if chat_history:
        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [HumanMessage(content=f"New question: {user_question}")]
        
        result = model.invoke(messages)
        search_question = result.content.strip()
    else:
        search_question = user_question
    

    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)
    history_context = format_chat_history(chat_history)
    
    # debugging docs
    # for i, doc in enumerate(docs, 1):
    #     lines = doc.page_content.split('\n')[:2]
    #     preview = '\n'.join(lines)
    #     print(f"  Doc {i}: {preview}...")

    combined_input = f"""Based on the following conversation history and documents, please answer this question: {user_question}

    Conversation history:
    {history_context}

    Documents:
    {"\n".join([f"- {doc.page_content}" for doc in docs])}

    Please provide a clear, helpful answer using only the information from this conversation history and these documents. If you can't find the answer there, say "I don't have enough information to answer that question based on the provided context."
    """
    
    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]  
    result = model.invoke(messages)
    answer = result.content
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    
    print(f"Answer: {answer}")
    return answer



def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("The End :3")
            break
            
        ask_questions(question)

if __name__ == "__main__":
    start_chat()
