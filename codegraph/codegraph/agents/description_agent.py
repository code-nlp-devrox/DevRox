import os
import openai
import logging
import json

logger = logging.getLogger("description_agent")
openai.api_key = os.getenv("OPENAI_API_KEY")

class DescriptionAgent:
    def __init__(self, model="gpt-4"):
        self.model = model

    def generate_descriptions(self, prompt):
        logger.info("Sending prompt to LLM:")
        logger.info(prompt)

        system_msg = (
            "You are a helpful assistant that creates documentation for code entities.\n"
            "Return JSON with 'short_description' and 'long_description'."
        )

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=1000
            )
            content = response["choices"][0]["message"]["content"].strip()
            data = json.loads(content)
            short_desc = data.get("short_description", "").strip()
            long_desc = data.get("long_description", "").strip()

            logger.info("LLM returned short and long descriptions.")
            return short_desc, long_desc

        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            return ("A brief summary is unavailable.",
                    "A detailed description is unavailable due to an error.")
