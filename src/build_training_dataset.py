import os
import csv
import argparse
import cv2
import numpy as np
import torch
import open_clip
from raga_lookup import get_rasa_for_raga

def extract_clip_features(video_path, model, preprocess, device):
    cap = cv2.VideoCapture(video_path)
    features_list = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Sample a frame roughly every 1 second (30 frames) to keep processing fast
        if frame_count % 30 == 0:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            from PIL import Image
            pil_img = Image.fromarray(image)
            image_input = preprocess(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                features_list.append(image_features.cpu().numpy().flatten())

        frame_count += 1
    cap.release()

    if len(features_list) == 0:
        return None
    return np.mean(features_list, axis=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args()

    print("Loading CLIP Model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    model = model.to(device)

    output_rows = []

    with open(args.manifest, mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_path = row['video_path']
            raga = row['raga']

            if not os.path.exists(video_path):
                print(f"File not found, skipping: {video_path}")
                continue

            print(f"Extracting features from: {video_path}...")
            features = extract_clip_features(video_path, model, preprocess, device)

            if features is not None:
                rasa = get_rasa_for_raga(raga)
                row_data = {
                    "video_path": video_path,
                    "raga_label": raga,
                    "rasa_label": rasa
                }
                for i, val in enumerate(features):
                    row_data[f"clip_feat_{i}"] = val
                output_rows.append(row_data)

    if output_rows:
        headers = ["video_path", "raga_label", "rasa_label"] + [f"clip_feat_{i}" for i in range(len(features))]
        with open(args.out, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"Dataset successfully created and saved to {args.out}!")
    else:
        print("Failed: No features were extracted from any videos.")

if __name__ == '__main__':
    main()