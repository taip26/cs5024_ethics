from datasets import load_dataset

# dataset = load_dataset(
#     "parquet",
#     data_files={
#         "train": [
#             f"https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/main/data/train-{i:05d}-of-00526.parquet"
#             for i in range(25)
#         ],
#         "test": [
#             f"https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/main/data/test-{i:05d}-of-00017.parquet"
#             for i in range(10)
#         ]
#     }
# )

# dataset["train"].save_to_disk("./openfake_dataset/train")
# dataset["test"].save_to_disk("./openfake_dataset/test")
# val_files = [
#     f"https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/main/data/train-{i:05d}-of-00526.parquet"
#     for i in range(25, 35)
# ]


# dataset = load_dataset(
#     "parquet",
#     data_files={"validation": val_files}
# )

# dataset["validation"].save_to_disk("./openfake_dataset/validation")

# forensynths = load_dataset("forensynths/forensynths")