import cohere
import fitz
from pinecone import Pinecone, ServerlessSpec


class VectorStore:

    def __init__(
        self,
        pdf_path: str,
        cohere_api_key: str,
        pinecone_api_key: str
    ):

        self.pdf_path = pdf_path

        self.co = cohere.Client(cohere_api_key)

        self.pinecone_api_key = pinecone_api_key

        self.chunks = []
        self.embeddings = []

        self.retrieve_top_k = 10
        self.rerank_top_k = 3

        # Initialize pipeline
        self.load_pdf()
        self.split_text()
        self.embed_chunks()
        self.index_chunks()

    # ---------------------------------------------------
    # Load PDF
    # ---------------------------------------------------
    def load_pdf(self):

        self.pdf_text = self.extract_text_from_pdf(
            self.pdf_path
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:

        text = ""

        with fitz.open(pdf_path) as pdf:

            for page_num in range(pdf.page_count):

                page = pdf.load_page(page_num)

                text += page.get_text("text")

        return text

    # ---------------------------------------------------
    # Split PDF text into chunks
    # ---------------------------------------------------
    def split_text(self, chunk_size=1000):

        sentences = self.pdf_text.split(". ")

        current_chunk = ""

        for sentence in sentences:

            if len(current_chunk) + len(sentence) < chunk_size:

                current_chunk += sentence + ". "

            else:

                self.chunks.append(
                    current_chunk.strip()
                )

                current_chunk = sentence + ". "

        if current_chunk:

            self.chunks.append(
                current_chunk.strip()
            )

    # ---------------------------------------------------
    # Generate embeddings
    # ---------------------------------------------------
    def embed_chunks(self, batch_size=90):

        total_chunks = len(self.chunks)

        for i in range(0, total_chunks, batch_size):

            batch = self.chunks[
                i:min(i + batch_size, total_chunks)
            ]

            response = self.co.embed(
                texts=batch,
                model="embed-english-v3.0",
                input_type="search_document"
            )

            batch_embeddings = response.embeddings

            self.embeddings.extend(batch_embeddings)

    # ---------------------------------------------------
    # Store vectors in Pinecone
    # ---------------------------------------------------
    def index_chunks(self):

        pc = Pinecone(
            api_key=self.pinecone_api_key
        )

        index_name = "rag-qa-bot"

        existing_indexes = pc.list_indexes().names()

        # Create index if not exists
        if index_name not in existing_indexes:

            pc.create_index(
                name=index_name,
                dimension=len(self.embeddings[0]),
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

        self.index = pc.Index(index_name)

        # Prepare metadata
        chunks_metadata = [
            {"text": chunk}
            for chunk in self.chunks
        ]

        # Unique IDs
        ids = [
            str(i)
            for i in range(len(self.chunks))
        ]

        # Create vectors
        vectors = list(
            zip(
                ids,
                self.embeddings,
                chunks_metadata
            )
        )

        # Upload to Pinecone
        self.index.upsert(
            vectors=vectors,
            namespace="documents"
        )

    # ---------------------------------------------------
    # Retrieve relevant chunks
    # ---------------------------------------------------
    def retrieve(self, query: str) -> list:

        # Generate query embedding
        query_emb = self.co.embed(
            texts=[query],
            model="embed-english-v3.0",
            input_type="search_query"
        ).embeddings

        # Search Pinecone
        res = self.index.query(
            vector=query_emb[0],
            top_k=self.retrieve_top_k,
            include_metadata=True,
            namespace="documents"
        )

        # Extract matched text chunks
        docs_to_rerank = [
            match["metadata"]["text"]
            for match in res["matches"]
        ]

        # Handle empty results
        if not docs_to_rerank:
            return []

        # Rerank results
        rerank_results = self.co.rerank(
            query=query,
            documents=docs_to_rerank,
            top_n=self.rerank_top_k,
            model="rerank-v4.0-pro"
        )

        # Final retrieved docs
        retrieved_docs = [
            {
                "text": docs_to_rerank[result.index]
            }
            for result in rerank_results.results
        ]

        return retrieved_docs