import json
from collections import defaultdict

business_file = r"C:\Users\HUAWEI\Downloads\CCAI422_Project_Complete\CCAI422_Project\code\data\yelp_academic_dataset_business.json"
review_file = r"C:\Users\HUAWEI\Downloads\CCAI422_Project_Complete\CCAI422_Project\code\data\yelp_academic_dataset_review.json"
output_file = r"C:\Users\HUAWEI\Downloads\CCAI422_Project_Complete\CCAI422_Project\code\data\review_small.json"

MAX_REVIEWS = 100000

# ---------------------------------------------------------
# 1) نقرأ business IDs
# ---------------------------------------------------------
print("Loading business IDs...")
business_ids = set()

with open(business_file, "r", encoding="utf8") as f:
    for line in f:
        obj = json.loads(line)
        business_ids.add(obj["business_id"])

print("Loaded", len(business_ids), "business IDs")

# ---------------------------------------------------------
# 2) نعدّ عدد المراجعات لكل user
# ---------------------------------------------------------
print("Counting user reviews...")
user_counts = defaultdict(int)

with open(review_file, "r", encoding="utf8") as fin:
    for line in fin:
        obj = json.loads(line)
        if obj["business_id"] in business_ids:
            user_counts[obj["user_id"]] += 1

# users اللي عندهم 3 مراجعات أو أكثر
valid_users = {u for u, c in user_counts.items() if c >= 3}

print("Valid users:", len(valid_users))

# ---------------------------------------------------------
# 3) نفلتر reviews بحيث:
#    - business_id موجود
#    - user_id موجود في valid_users
# ---------------------------------------------------------
print("Filtering reviews...")
count = 0

with open(review_file, "r", encoding="utf8") as fin, open(output_file, "w", encoding="utf8") as fout:
    for line in fin:
        obj = json.loads(line)

        if obj["business_id"] in business_ids and obj["user_id"] in valid_users:
            fout.write(line)
            count += 1

        if count >= MAX_REVIEWS:
            break

print("Done! Saved:", count, "clean reviews")
