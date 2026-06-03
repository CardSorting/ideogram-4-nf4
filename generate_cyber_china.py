import os
import time
import requests
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "social_examples")

SCREENSHOTS = [
    {
        "name": "cyber_china_summon_9_16",
        "format": "Summon Screen (9:16)",
        "width": 1024,
        "height": 1792,
        "prompt": "A high-fidelity anime app store screenshot of an eastern Chinese cyberpunk gacha game. A legendary female warrior character with long black braided hair, a glowing cybernetic jade arm, and flowing red traditional Hanfu robes, emerging from a giant holographic golden dragon seal. Neon ink wash brush strokes in the background, a glowing 'SSR' and 'JADE CLAN' badge, futuristic sci-fi HUD menu overlays with Chinese calligraphy buttons.",
        "description": "Astral summoning screen where an SSR female warrior with a glowing cybernetic jade arm is summoned through a holographic golden dragon seal."
    },
    {
        "name": "cyber_china_combat_4_3",
        "format": "Active Combat Screen (4:3)",
        "width": 1152,
        "height": 864,
        "prompt": "A high-fidelity anime app store screenshot of a Chinese wuxia cyberpunk gacha game battle. A sleek character wielding a glowing neon-cyan guzheng (zither) that shoots sonic laser waves at a giant mechanical terra-cotta soldier. Set in a neon-lit ancient pagoda courtyard with holographic cherry blossom petals. Futuristic game HUD with action buttons, health bar, combo counter reading 'WUXIA STRIKE!', and skill cooldown dials.",
        "description": "Active wuxia battle showing combat against a giant mechanical terracotta warrior in a neon pagoda garden, utilizing a laser zither."
    },
    {
        "name": "cyber_china_upgrade_16_9",
        "format": "Character Upgrade Screen (16:9)",
        "width": 1920,
        "height": 1088,
        "prompt": "A high-fidelity anime app store screenshot of a Chinese xianxia cyberpunk gacha game lobby. An interactive character screen showing an elegant sword cultivator with cybernetic visor glasses, standing next to a glowing holographic array of flying swords. Interactive UI menu showing stats like 'Qi Level', weapon upgrade slots with jade artifacts, and standard sci-fi borders.",
        "description": "Lobby and character upgrade menu displaying a sword cultivator, flying holographic swords array, 'Qi Level' stats, and sci-fi equipment slots."
    }
]

def generate_screenshot(shot):
    name = shot["name"]
    fmt = shot["format"]
    width = shot["width"]
    height = shot["height"]
    prompt = shot["prompt"]
    
    print(f"[{fmt}] Submitting Eastern Cyber-Gacha generation request...")
    payload = {
        "prompt": prompt,
        "model": "ideogram-4-nf4",
        "width": width,
        "height": height,
        "sampler_preset": "V4_TURBO_12"
    }
    
    try:
        response = requests.post(f"{BASE_URL}/generate", json=payload, timeout=120)
        response.raise_for_status()
        job_id = response.json()["job_id"]
        print(f"[{fmt}] Job submitted. ID: {job_id}. Polling...")
        
        start_time = time.time()
        while time.time() - start_time < 300:
            result_resp = requests.get(f"{BASE_URL}/result/{job_id}", timeout=20)
            if result_resp.status_code == 200:
                if result_resp.headers.get("Content-Type") == "image/png":
                    output_path = os.path.join(OUTPUT_DIR, f"{name}.png")
                    with open(output_path, "wb") as f:
                        f.write(result_resp.content)
                    print(f"[{fmt}] Success! Saved to {output_path} in {int(time.time() - start_time)}s.")
                    return True
                else:
                    status_data = result_resp.json()
                    status = status_data.get("status")
                    if status == "failed":
                        print(f"[{fmt}] Generation failed: {status_data.get('error')}")
                        return False
            time.sleep(5)
            
        print(f"[{fmt}] Polling timed out.")
        return False
    except Exception as e:
        print(f"[{fmt}] Error during generation: {e}")
        return False

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Starting Eastern Cyber-Gacha App Screenshots Generation...")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Execute concurrently using thread pool
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(generate_screenshot, SCREENSHOTS))
        
    success_count = sum(1 for r in results if r)
    print(f"\nGenerations finished. Success: {success_count}/{len(SCREENSHOTS)}")
    
    # Write the app_screenshots.md file
    md_path = os.path.join(OUTPUT_DIR, "app_screenshots.md")
    print(f"Writing screenshots documentation to {md_path}...")
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Cyber Wuxia/Xianxia Gacha Game - App Store Screenshots\n\n")
        f.write("Fictional app store screenshots showcasing **Cyber Dynasty: Jade & Neon**, a Neo-traditional Chinese cyber-fantasy gacha game.\n\n")
        f.write("---\n\n")
        
        for shot in SCREENSHOTS:
            f.write(f"## {shot['format']} - {shot['width']}x{shot['height']}\n\n")
            f.write(f"**Concept**: {shot['description']}\n\n")
            f.write("### Prompt Used:\n")
            f.write("```text\n")
            f.write(shot["prompt"] + "\n")
            f.write("```\n\n")
            f.write("### Generated Screenshot Preview:\n\n")
            f.write(f"![Screenshot Preview]({shot['name']}.png)\n\n")
            f.write("---\n\n")
            
    print("Documentation file written successfully!")

if __name__ == "__main__":
    main()
