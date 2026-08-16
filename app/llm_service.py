class LLMService:
    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "Nie znaleziono odpowiednich informacji w dokumencie."

        return (
            "Na podstawie znalezionego kontekstu:\n\n"
            f"{context}\n\n"
            f"Pytanie: {query}"
        )