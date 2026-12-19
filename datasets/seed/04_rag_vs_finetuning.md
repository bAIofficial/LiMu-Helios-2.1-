# Retrieval and fine-tuning: a short seed note

Retrieval-augmented generation (RAG) and fine-tuning solve different problems. RAG stores documents in a database and retrieves relevant passages when a question is asked. The language model reads those passages as context and can cite them. Adding a document to a knowledge database does not change the model weights.

Fine-tuning trains a model, or a small adapter attached to it, on example inputs and expected outputs. LoRA freezes the base model weights and trains a small set of low-rank adapter matrices. QLoRA first quantizes the base model to 4 bits and then trains LoRA adapters. Fine-tuning can change behavior and style, but it does not guarantee that new facts are stored reliably.

A local assistant often uses both: RAG for a large, updatable collection of sources, and optional fine-tuning for consistent behavior or task format. Neither method makes offline knowledge automatically current. For current facts, stored documents must be refreshed from sources, and their dates must be shown.

This note is a small original seed document for LiMu Helios.
