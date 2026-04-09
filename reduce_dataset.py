import os
import random

def reduce_dataset(data_dir, max_train=2000, max_val=500):
    splits = {
        'train': max_train,
        'val': max_val
    }
    
    for split, max_imgs in splits.items():
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        for cls in os.listdir(split_dir):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
                
            files = os.listdir(cls_dir)
            if len(files) > max_imgs:
                print(f"Reducing {split}/{cls} from {len(files)} to {max_imgs} images...")
                # Randomly select files to KEEP
                keep_files = set(random.sample(files, max_imgs))
                
                # Delete the rest
                deleted_count = 0
                for f in files:
                    if f not in keep_files:
                        os.remove(os.path.join(cls_dir, f))
                        deleted_count += 1
                
                print(f"  -> Deleted {deleted_count} files in {split}/{cls}.")
            else:
                print(f"Skipping {split}/{cls}, only has {len(files)} images.")

if __name__ == "__main__":
    data_dir = r"c:\Users\ridha\LLM_project\ignis_vision\data"
    reduce_dataset(data_dir, max_train=200, max_val=50)
    print("Dataset aggressively reduced for faster training!")
