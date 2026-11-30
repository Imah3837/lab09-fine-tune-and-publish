from huggingface_hub import create_repo

repo_id = "imah3837/lab09-ticket-sorter"

create_repo(
    repo_id=repo_id,
    repo_type="model",
    exist_ok=True,
)

print("Repository ready:")
print(repo_id)