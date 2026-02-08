import sys
from pathlib import Path
from src.bot.reflection_bot import get_bot
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def main():
    # Initialize bot
    bot = get_bot()

    print("Codebase Analysis Chatbot")
    print("Type 'exit' to quit")
    print("-" * 50)

    while True:
        # Get user input
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == 'exit':
            break

        try:
            print("\nAnalyzing...")
            response = bot.analyze(user_input)
            print(f"\nBot: {response}")
        except Exception as e:
            print(f"\nError: {str(e)}")
            print("Please try rephrasing your question.")

    print("\nThanks for using the Codebase Analysis Bot!")


if __name__ == "__main__":
    main()