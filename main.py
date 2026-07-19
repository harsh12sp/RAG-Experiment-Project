from app.ingestion import build_knowledge_base
from app.query_engine import ask_questions


def main():
    while True:
        print("\nExperiment RAG")
        print("----------------------------------------")
        print("1. Build / Rebuild Index")
        print("2. Ask Questions Using Existing Index")
        print("3. Exit")

        choice = input("Enter your choice: ").strip()

        match choice:
            case "1":
                build_knowledge_base()

            case "2":
                try:
                    ask_questions()
                except Exception as error:
                    print(f"Failed to start query engine: {error}")

            case "3":
                print("Goodbye.")
                break

            case _:
                print("Invalid choice.")


if __name__ == "__main__":
    main()