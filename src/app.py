import streamlit as st
from vectorstore import VectorStore
from chatbot import Chatbot

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="Document QA Bot",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# Main App
# -----------------------------
def main():

    st.title("🤖 RAG Document Question Answering System")

    st.markdown("""
    Upload a PDF document and ask questions based on its content.
    """)

    # -----------------------------
    # Session State
    # -----------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None

    # -----------------------------
    # Sidebar
    # -----------------------------
    with st.sidebar:

        st.header("🔑 API Keys")

        cohere_api_key = st.text_input(
            "Cohere API Key",
            type="password"
        )

        pinecone_api_key = st.text_input(
            "Pinecone API Key",
            type="password"
        )

        st.markdown("---")

        st.header("📄 Upload PDF")

        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"]
        )

        process_button = st.button("Process Document")

    # -----------------------------
    # Process PDF
    # -----------------------------
    if process_button:

        if not uploaded_file:
            st.warning("Please upload a PDF file.")
            return

        if not cohere_api_key or not pinecone_api_key:
            st.warning("Please enter all API keys.")
            return

        try:

            with st.spinner("Processing PDF and creating embeddings..."):

                # Save uploaded file
                pdf_path = "uploaded_document.pdf"

                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.read())

                # Create Vector Store
                vectorstore = VectorStore(
                    pdf_path,
                    cohere_api_key,
                    pinecone_api_key
                )

                # Create Chatbot
                chatbot = Chatbot(
                    vectorstore,
                    cohere_api_key
                )

                # Store in session
                st.session_state.vectorstore = vectorstore
                st.session_state.chatbot = chatbot

            st.success("Document processed successfully!")

        except Exception as e:
            st.error(f"Error processing document: {str(e)}")

    # -----------------------------
    # Chat Interface
    # -----------------------------
    st.header("💬 Ask Questions")

    user_query = st.text_input(
        "Enter your question:"
    )

    ask_button = st.button("Ask Question")

    if ask_button:

        if st.session_state.chatbot is None:
            st.warning("Please process a document first.")
            return

        if not user_query.strip():
            st.warning("Please enter a question.")
            return

        try:

            with st.spinner("Generating answer..."):

                response, retrieved_docs = (
                    st.session_state.chatbot.respond(user_query)
                )

                # Build final response text
                accumulated_response = response

                # for event in response:

                #     if event.event_type == "text-generation":
                #         accumulated_response += event.text

                # Save history
                st.session_state.chat_history.append(
                    {
                        "question": user_query,
                        "answer": accumulated_response,
                        "docs": retrieved_docs
                    }
                )

        except Exception as e:
            st.error(f"Error generating response: {str(e)}")

    # -----------------------------
    # Display Chat History
    # -----------------------------
    if st.session_state.chat_history:

        st.markdown("---")
        st.header("📝 Conversation History")

        for chat in reversed(st.session_state.chat_history):

            st.markdown(f"### 🙋 Question")
            st.write(chat["question"])

            st.markdown(f"### 🤖 Answer")
            st.write(chat["answer"])

            with st.expander("📚 Retrieved Context"):

                for i, doc in enumerate(chat["docs"]):

                    st.markdown(f"**Document Chunk {i+1}:**")

                    st.write(doc["text"])

            st.markdown("---")


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    main()