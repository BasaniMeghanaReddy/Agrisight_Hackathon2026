import os
import shutil
import glob
import random
import secrets
import string

# Define paths
source_folder = ""
destination_folder = ""

# Define train/val split ratios
train_ratio = 0.9
val_ratio = 0.1

# Ensure YOLOv11 folder structure exists
for split in ['train', 'val']:
    os.makedirs(os.path.join(destination_folder, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(destination_folder, 'labels', split), exist_ok=True)

# Get all image files
image_files = glob.glob(os.path.join(source_folder, "*.png"))

# Filter only images that have annotation files
valid_images = [img for img in image_files if os.path.exists(os.path.splitext(img)[0] + ".txt")]

# Shuffle for randomness
random.shuffle(valid_images)

# Split data
train_size = int(len(valid_images) * train_ratio)
train_files = valid_images[:train_size]
val_files = valid_images[train_size:]

# Helper function to generate a unique random string
def generate_random_string(length=8, existing_names=set()):
    chars = string.ascii_lowercase + string.digits
    while True:
        rand_str = ''.join(secrets.choice(chars) for _ in range(length))
        if rand_str not in existing_names:
            existing_names.add(rand_str)
            return rand_str

# Function to copy and rename files
def copy_files(file_list, split, used_names):
    for img_file in file_list:
        new_name = generate_random_string(8, used_names)
        new_img_name = new_name + ".png"
        new_txt_name = new_name + ".txt"

        # Paths
        img_dest = os.path.join(destination_folder, 'images', split, new_img_name)
        label_dest = os.path.join(destination_folder, 'labels', split, new_txt_name)

        # Source annotation
        annotation_file = os.path.splitext(img_file)[0] + ".txt"

        # Copy with new names
        shutil.copy(img_file, img_dest)
        shutil.copy(annotation_file, label_dest)

# Keep track of all used names to avoid duplicates
used_names = set()

# Copy and rename
copy_files(train_files, 'train', used_names)
copy_files(val_files, 'val', used_names)

print("Dataset successfully organized and randomly renamed into YOLOv11 format!")

