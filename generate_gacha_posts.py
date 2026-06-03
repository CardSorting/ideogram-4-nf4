import os
import time
import requests
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "social_examples")

POSTS = [
    {
        "name": "gacha_summon_16_9",
        "format": "Twitter/X Post (16:9)",
        "width": 1920,
        "height": 1088,
        "prompt": "A high-fidelity anime gacha game summon screen screenshot. A gorgeous male character with flowing white hair and glowing blue eyes, holding a broadsword, is emerging from a massive, shattered stained-glass rose window. Constellations and stardust swirling in the background, a gold 'SSR' emblem glowing brightly in the upper left, anime UI HUD overlays with a 'Skip' button, character stats, and a 'Tap to Continue' text.",
        "platform": "Twitter/X",
        "copy": """🐦 **Twitter/X Post (16:9)**
--------------------------------------------
✨ **STAINED-GLASS ASTRAL SUMMON UNLOCKED!** ✨

The stars have aligned! Say hello to 🌟 **KAELEN: VOID SENTINEL** 🌟, our newest 5-Star SSR Shadow-Weaver!

His unique passive *'Fate Shatter'* breaks the cosmic summon window, bringing unparalleled AoE void damage to your team. 

Who’s pulling for him today? Drop your summon screenshots below! 👇

#AetherNexusStarfall #GachaGame #NewCharacter #AnimeGame #RPG #MobileGaming"""
    },
    {
        "name": "gacha_combat_4_5",
        "format": "Instagram Post (4:5)",
        "width": 1024,
        "height": 1280,
        "prompt": "A high-fidelity anime gacha game combat screen screenshot. A sleek female ninja character running on the side of a futuristic neon skyscraper wall, fighting a giant dark mech. Cyberpunk HUD interface with health bars, combo counter reading '99 HIT!', skill buttons with icons, spherical gravity-shift dial on the bottom right, motion blur, sparks, dynamic angle.",
        "platform": "Instagram",
        "copy": """📸 **Instagram Post (4:5)**
--------------------------------------------
🌀 **GRAVITY DEFIED. COMBAT REDEFINED.** 🌀

Take a look at *Aether Nexus: Starfall's* gravity-shifting combat mechanic in action! ⚔️

Run on walls, drop down on mechs, and stack up those combos to unleash ultimate burst skills! No ground? No problem. Flip your perspective and dominate the battleground! 

Which boss are you taking on first? 🎮

#AetherNexus #Gacha #AnimeRPG #MobileGaming #ActionRPG #AnimeCombat #GamingCommunity #IndieDev #GachaGaming"""
    },
    {
        "name": "gacha_lobby_9_16",
        "format": "TikTok/Story (9:16)",
        "width": 1024,
        "height": 1792,
        "prompt": "A high-fidelity anime gacha game lobby screen screenshot. A beautiful female character with pink hair wearing a sci-fi kimono, standing on a floating balcony in a glowing cosmic sky garden. Futuristic UI HUD overlays showing level 60, stamina bar, currency icons (25,000 crystals), mailbox icon with notification dot, and standard menu buttons on the edges.",
        "platform": "TikTok/Story",
        "copy": """🎵 **TikTok/Story (9:16)**
--------------------------------------------
Welcome back to your Sky Garden Sanctuary, Nexus-farer! 🌸✨

Meet Lumina, the Star Oracle, waiting for you in the lobby. Don't forget to claim your pre-registration rewards from the mail (25,000 Crystals! 💎) and check your stamina levels before descending into the Aether flow!

Tap the link in bio to download now! 🚀

#AetherNexus #AnimeLobby #Waifu #GachaLife #GachaCommunity #GamingLobby #MobileGacha #Fyp #Gaming"""
    }
]

def generate_post_image(post):
    name = post["name"]
    fmt = post["format"]
    width = post["width"]
    height = post["height"]
    prompt = post["prompt"]
    
    print(f"[{fmt}] Submitting gacha screenshot generation...")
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
    print(f"Starting Gacha Game Social Campaign Generation...")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Run requests concurrently using thread pool
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(generate_post_image, POSTS))
        
    success_count = sum(1 for r in results if r)
    print(f"\nGenerations finished. Success: {success_count}/{len(POSTS)}")
    
    # Write the social_posts.md file
    md_path = os.path.join(OUTPUT_DIR, "social_posts.md")
    print(f"Writing social media posts copy to {md_path}...")
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Fictional Anime Gacha Game Social Media Posts\n\n")
        f.write("This file contains the trendy social media posts matching the fictional screenshots generated for **Aether Nexus: Starfall**.\n\n")
        f.write("---\n\n")
        
        for post in POSTS:
            f.write(f"## {post['format']}\n\n")
            f.write(f"**Aspect Ratio**: {post['width']}:{post['height']} | **Platform**: {post['platform']}\n\n")
            f.write("### Social Copy:\n")
            f.write("```text\n")
            f.write(post["copy"] + "\n")
            f.write("```\n\n")
            f.write("### Generated Screenshot Preview:\n\n")
            f.write(f"![Screenshot Preview]({post['name']}.png)\n\n")
            f.write("---\n\n")
            
    print("Social posts file written successfully!")

if __name__ == "__main__":
    main()
