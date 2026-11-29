def get_relevant_documents(vectorstore, query):
    docs = vectorstore.similarity_search(
        query,
        k=6
    )
    return docs

    results = retriever.invoke(query)

    return results