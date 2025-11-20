import os
import random
import time
import requests
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
prompt_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_PROMPT_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_PROMPT_ENDPOINT"),
    api_version=os.getenv("AZURE_API_VERSION")
)

# === CLIENT 2 — IMAGE GENERATION ===
image_client = AzureOpenAI(
    api_key=os.getenv("AZURE_IMAGE_API_KEY"),
    azure_endpoint=os.getenv("AZURE_IMAGE_ENDPOINT"),
    api_version=os.getenv("AZURE_IMAGE_API_VERSION")
)

# === Configuration ===
NUM_IMAGES = 2  # change to 50
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Load base prompt ===
with open("base_prompt.txt", "r",encoding="utf-8") as f:
    base_prompt = f.read().strip()

# === Variation lists ===
scenes = [
    "quiet residential street in a Tier 2 Indian city",
    "crowded local marketplace with small solar-powered shops",
    "school rooftop where students watch the installation",
    "corporate building terrace with solar panels",
    "village community center with people gathered",
    "modern apartment complex with solar array",
    "busy roadside tea stall lit by solar lamps",
    "temple courtyard with solar-powered lights",
    "small factory unit installing rooftop panels",
    "rural home surrounded by trees and fields"
]

times_of_day = ["morning", "noon", "evening", "golden hour", "night"]
weather_conditions = ["clear sky", "after rain", "sunny", "cloudy", "hazy"]
moods = ["peaceful", "busy", "vibrant", "hopeful", "calm"]
scene_types = [
    "residential neighborhood",
    "bustling market street",
    "school rooftop",
    "corporate office terrace",
    "village courtyard",
    "small-town shopfront",
    "local government building",
    "bus stop area",
    "community park",
]

location_details = [
    "two-storey home with tiled roof",
    "street lined with solar-lit shops",
    "modern school building",
    "office terrace with solar inverter",
    "village lane with small houses",
]

examples_of_settings = [
    "a tea stall corner",
    "children playing cricket",
    "a temple nearby",
    "scooters parked by a gate",
    "vegetable stalls",
]

human_activities = [
    "a technician checking solar panels",
    "a shopkeeper turning on solar lights",
    "a family having evening tea",
    "a child studying under solar light",
    "neighbors chatting near gate",
]

extra_elements = [
    "birds flying",
    "a dog sitting near entrance",
    "a tree with hanging lights",
    "local tea stall smoke",
    "a bicycle leaning on wall",
]


def rewrite_prompt_with_gpt(prompt_text):
    try:
        response = prompt_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an AI creative prompt engineer. Make scene descriptions vivid, cinematic, and natural."},
                {"role": "user", "content": f"Rewrite this prompt with richer imagery but same meaning:\n{prompt_text}"}
            ],
            temperature=0.9
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error while rewriting prompt: {e}")
        return prompt_text  


def generate_image_from_prompt(prompt_text, idx):
    """Generate image using DALL·E / GPT-Image-1"""
    try:
        response = image_client.images.generate(
            model= "dall-e-3",
            prompt= prompt_text,
            size="1792x1024"
        )
        image_url = response.data[0].url
        image_data = requests.get(image_url).content

        img_path = os.path.join(OUTPUT_DIR, f"image_{idx:02d}.png")
        with open(img_path, "wb") as f:
            f.write(image_data)

        # Log the prompt
        with open(os.path.join(OUTPUT_DIR, "prompts_log.txt"), "a") as log:
            log.write(f"Image {idx:02d}:\n{prompt_text}\n\n")

        print(f"Saved {img_path}")
    except Exception as e:
        print(f"Image generation failed for {idx}: {e}")


# === Main Loop ===
print("Starting image generation...")

for i in range(1, NUM_IMAGES + 1):
    filled_prompt = base_prompt.format(
    time_of_day=random.choice(["morning", "noon", "golden hour", "evening"]),
    scene_type=random.choice(scene_types),
    location_detail=random.choice(location_details),
    examples_of_setting=random.choice(examples_of_settings),
    human_activity=random.choice(human_activities),
    extra_elements=random.choice(extra_elements)
)
    # Step 1: Rewrite prompt creatively using ChatGPT
    creative_prompt = rewrite_prompt_with_gpt(filled_prompt)
    print(f"→ Creative prompt ready")

    # Step 2: Generate and save image
    generate_image_from_prompt(creative_prompt, i)

    # Sleep a bit between requests to avoid rate limits
    time.sleep(3)

print(" All images generated successfully! Check the 'output' folder.")
