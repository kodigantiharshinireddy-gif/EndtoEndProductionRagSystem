from app.config import settings

print("AWS key loaded:", bool(settings().aws_access_key_id))
print("AWS Region:", settings().aws_region)
print("Bedrock Embed Model:", settings().bedrock_embed_model)
