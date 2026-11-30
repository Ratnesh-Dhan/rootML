import os
import gc
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from model import CNN

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

WINDOW_SIZE = 16
STRIDE = 16
BATCH_SIZE = 1024
NUM_CLASSES = 5
IMAGE_TO_WORKERS = 4
PATCH_ROWS_PER_CHUNK = 128

torch.set_num_threads(4)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# Full image directory
IMAGE_ROOT = (
    "/mnt/z/DATASETS/CoalFullImagesC&DBM/modifidHimanshuFiles"
)

RESULT_ROOT = "./resultsHimanshu3september"
os.makedirs(RESULT_ROOT,exist_ok=True)


# ============================================================
# Model checkpoints
# ============================================================
# adadelta fold 1 : adam fold 2 : nadam fold 1 : rmsprop fold 1 : adamW fold 2 : adagrad fold 4
MODEL_PATHS = {
    "Adam": (
        "./models_aug24_2026_100_epochs/Adam/"
        "checkpoint_best_weights.pth"
    ),

    "Adadelta": (
        "./models_aug24_2026_100_epochs/Adadelta/"
        "checkpoint_best_weights.pth"
    ),

    "Adagrad": (
        "./models_aug24_2026_100_epochs/Adagrad/"
        "checkpoint_best_weights.pth"
    ),

    "AdamW": (
        "./models_aug24_2026_100_epochs/AdamW/"
        "checkpoint_best_weights.pth"
    ),

    "Nadam": (
        "./models_aug24_2026_100_epochs/Nadam/"
        "checkpoint_best_weights.pth"
    ),

    "RMSprop": (
        "./models_aug24_2026_100_epochs/RMSprop/"
        "checkpoint_best_weights.pth"
    ),
}

# ============================================================
# Parallel image loading
# ============================================================
def read_image(image_path):
    img = cv2.imread(image_path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return image_path, img

def parallel_image_reader(image_paths, max_workers=IMAGE_TO_WORKERS):
    paths = iter(image_paths)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending = set()

        # Initially submit a limited number of tasks.
        for _ in range(max_workers * 2):
            try:
                path = next(paths)
                pending.add(executor.submit(read_image, path))
            except StopIteration:
                break
        
        while pending: 
            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for future in done:
                yield future.result()
                # Submit another image when one finishes.
                try:
                    path = next(paths)
                    pending.add(executor.submit(read_image, path))
                except StopIteration:
                    pass

# ============================================================
# Load model
# ============================================================

def load_model(model_path):
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {model_path}"
        )

    model = CNN(
        num_classes=NUM_CLASSES
    )

    # checkpoint = torch.load(
    #     model_path,
    #     map_location=DEVICE
    # )

    # Our training script saved this format
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# Sliding Window Inference
# ============================================================


def sliding_window_inference(
    model,
    image,
    window_size=16,
    stride=16,
    class_num=5,
):
    h, w, _ = image.shape

    if h < window_size or w < window_size:
        raise ValueError(
            f"Image dimensions {h}x{w} are smaller "
            f"than window size {window_size}"
        )

    # Convert image to RGB float tensor [1, C, H, W].
    image_tensor = torch.from_numpy(
        np.ascontiguousarray(image)
    ).permute(2, 0, 1).unsqueeze(0)

    image_tensor = image_tensor.to(
        device=DEVICE,
        dtype=torch.float32
    ).div_(255.0)

    # Number of sliding-window positions.
    patch_rows = (h - window_size) // stride + 1
    patch_cols = (w - window_size) // stride + 1

    # Process only this many patch rows at a time.
    PATCH_ROWS_PER_CHUNK = 128

    counts = torch.zeros(
        class_num,
        dtype=torch.int64,
        device=DEVICE
    )

    with torch.inference_mode():

        for row_start in range(
            0,
            patch_rows,
            PATCH_ROWS_PER_CHUNK
        ):

            row_end = min(
                row_start + PATCH_ROWS_PER_CHUNK,
                patch_rows
            )

            # Crop the exact image region needed for this group
            # of sliding-window rows.
            y_start = row_start * stride

            y_end = min(
                (row_end - 1) * stride + window_size,
                h
            )

            image_chunk = image_tensor[
                :,
                :,
                y_start:y_end,
                :
            ]

            patches = F.unfold(
                image_chunk,
                kernel_size=window_size,
                stride=stride
            )

            # [1, C * K * K, N] -> [N, C, K, K]
            patches = patches.squeeze(0).transpose(0, 1)

            patches = patches.reshape(
                -1,
                3,
                window_size,
                window_size
            )

            # Run model in smaller inference batches.
            for i in range(0, patches.shape[0], BATCH_SIZE):

                batch = patches[i:i + BATCH_SIZE]

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=DEVICE.type == "cuda"
                ):
                    outputs = model(batch)

                predictions = outputs.argmax(dim=1)

                batch_counts = torch.bincount(
                    predictions,
                    minlength=class_num
                )

                counts += batch_counts

            del patches, image_chunk

    counts = counts.cpu().numpy()

    return (
        int(counts[0]),
        int(counts[1]),
        int(counts[2]),
        int(counts[3]),
        int(counts[4])
    )



# ============================================================
# Main
# ============================================================

print("=" * 70)
print("PYTORCH SLIDING WINDOW INFERENCE")
print("=" * 70)

print(f"Device: {DEVICE}")

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

print()


# ============================================================
# Process every optimizer
# ============================================================

for optimizer_name, model_path in MODEL_PATHS.items():

    print("\n")
    print("=" * 70)
    print(
        f"Currently running: {optimizer_name}"
    )
    print("=" * 70)

    if not os.path.exists(model_path):

        print(
            f"WARNING: Model not found:\n"
            f"{model_path}"
        )

        continue

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        model_path
    )

    # --------------------------------------------------------
    # Result directory
    # --------------------------------------------------------

    result_folder = os.path.join(
        RESULT_ROOT,
        optimizer_name
    )

    os.makedirs(
        result_folder,
        exist_ok=True
    )

    image_folder = os.path.join(
        result_folder,
        "images"
    )

    os.makedirs(
        image_folder,
        exist_ok=True
    )

    output_file = os.path.join(
        result_folder,
        "final_output_new_full.txt"
    )

    # --------------------------------------------------------
    # Output file
    # --------------------------------------------------------

    with open(
        output_file,
        "w"
    ) as f:

        # ----------------------------------------------------
        # Outer folders
        # ----------------------------------------------------

        outer_folders = sorted(
            os.listdir(IMAGE_ROOT)
        )

        for outer_folder in outer_folders:

            folder_path = os.path.join(
                IMAGE_ROOT,
                outer_folder
            )

            # Skip files
            if not os.path.isdir(
                folder_path
            ):
                continue

            # ------------------------------------------------
            # Only JPG files
            # ------------------------------------------------

            actual_files = sorted([
                file_name
                for file_name in os.listdir(folder_path)
                if file_name.lower().endswith(".jpg")
            ])

            if len(actual_files) == 0:
                continue

            print(
                f"\nFolder: {outer_folder}"
            )

            print(
                f"Total images: "
                f"{len(actual_files)}"
            )

            total_mineral_percentage = 0.0

            # ------------------------------------------------
            # Process images
            # ------------------------------------------------

            # --------------------------------------------------------
            # Process images using parallel CPU loading
            # --------------------------------------------------------

            image_paths = [
                os.path.join(folder_path, file_name)
                for file_name in actual_files
            ]

            processed_images = 0

            for image_path, img in tqdm(
                parallel_image_reader(image_paths),
                total=len(image_paths),
                desc=outer_folder
            ):

                file_name = os.path.basename(image_path)

                if img is None:
                    print(f"WARNING: Could not read {image_path}")
                    continue

                # ----------------------------------------------------
                # GPU sliding window inference
                # ----------------------------------------------------

                (
                    cavity,
                    cavity_filled,
                    inertinite,
                    minerals,
                    vitrinite
                ) = sliding_window_inference(
                    model,
                    img,
                    window_size=WINDOW_SIZE,
                    stride=STRIDE,
                    class_num=NUM_CLASSES
                )

                # ----------------------------------------------------
                # Percentages
                # ----------------------------------------------------

                total_number = (
                    cavity
                    + cavity_filled
                    + inertinite
                    + minerals
                    + vitrinite
                )

                if total_number == 0:
                    continue

                cavity_percentage = round(
                    cavity / total_number * 100, 2
                )

                cavity_filled_percentage = round(
                    cavity_filled / total_number * 100, 2
                )

                inertinite_percentage = round(
                    inertinite / total_number * 100, 2
                )

                minerals_percentage = round(
                    minerals / total_number * 100, 2
                )

                vitrinite_percentage = round(
                    vitrinite / total_number * 100, 2
                )

                # ----------------------------------------------------
                # Mineral percentage
                # ----------------------------------------------------

                total_mineral_percentage += (
                    minerals_percentage
                    + cavity_filled_percentage
                )

                processed_images += 1

            # ----------------------------------------------------
            # Folder statistics
            # ----------------------------------------------------

            total_images = processed_images

            if total_images == 0:
                print(f"No valid images processed in {outer_folder}")
                continue

            average = total_mineral_percentage / total_images
            average_ash = average / 1.1

            print(
                f"Optimizer used = "
                f"{optimizer_name}"
            )

            print(
                f"Total mineral % = "
                f"{total_mineral_percentage}"
            )

            print(
                f"Average mineral % = "
                f"{average}"
            )

            print(
                f"Average ash % = "
                f"{average_ash}"
            )

            # ----------------------------------------------------
            # Save results
            # ----------------------------------------------------

            f.write(
                f"{outer_folder} "
                f"Total mineral %: "
                f"{total_mineral_percentage}\n"
            )

            f.write(
                f"{outer_folder} "
                f"Average mineral %: "
                f"{average}\n"
            )

            f.write(
                f"{outer_folder} "
                f"Average ash %: "
                f"{average_ash}\n"
            )

            f.write(
                "-" * 40
                + "\n"
            )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()

print("\nInference complete.")