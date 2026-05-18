import cohere
import uuid

class Chatbot:

    def __init__(self, vectorstore, cohere_api_key: str):

        # Vector database handler
        self.vectorstore = vectorstore

        # Unique conversation ID for memory
        self.conversation_id = str(uuid.uuid4())

        # Initialize Cohere client
        self.co = cohere.Client(cohere_api_key)

        # System prompt for better answers
        self.system_prompt = """
        You are an intelligent RAG-based document assistant.

        Your task is to answer questions ONLY using the provided document context.

        Guidelines:
        - Be clear and concise.
        - If the answer is not present in the document, say:
          "I could not find relevant information in the uploaded document."
        - Summarize long answers properly.
        - Maintain conversational continuity.
        """

    # -----------------------------------
    # Generate chatbot response
    # -----------------------------------
    def respond(self, user_message: str):

        try:

            # -----------------------------------
            # Retrieve relevant chunks
            # -----------------------------------
            retrieved_docs = self.vectorstore.retrieve(user_message)

            # -----------------------------------
            # If no documents found
            # -----------------------------------
            if not retrieved_docs:
                fallback_response = (
                    "I could not find relevant information "
                    "in the uploaded document."
                )
                return fallback_response, []

            # -----------------------------------
            # Generate streamed response
            # -----------------------------------
            response_stream = self.co.chat_stream(

                model="command-a-03-2025",
                message=user_message,
                documents=retrieved_docs,
                preamble=self.system_prompt,
                conversation_id=self.conversation_id,
                temperature=0.3,
            )

            # -----------------------------------
            # Collect final response text
            # -----------------------------------
            final_response = ""

            for event in response_stream:
                if event.event_type == "text-generation":
                    final_response += event.text

            # -----------------------------------
            # Return final answer + retrieved docs
            # -----------------------------------
            return final_response, retrieved_docs

        except Exception as e:
            error_message = f"Error generating response: {str(e)}"
            return error_message, []