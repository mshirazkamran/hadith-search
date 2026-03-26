# Hadith Search using RAG (Sahih Bukhari)

<small>*Note: this repo is only for public view, the original repo is private*</small>

A Retrieval-Augmented Generation (RAG) based search system for exploring Sahih Bukhari with semantic search, validation, and concise summaries.

Live: https://thehadith.netlify.app

## Overview

This project enables users to search hadiths using embeddings and vector search, followed by validation and summarization using language models. The dataset is limited to Sahih Bukhari to maintain authenticity and focus.

## Tech Stack

### Backend  
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)  ![Python](https://img.shields.io/badge/Python-3.x-blue)  ![Qdrant](https://img.shields.io/badge/Qdrant-VectorDB-red)  ![BGE](https://img.shields.io/badge/Embeddings-bge--small--en--v1.5-orange)  

- FastAPI (Python)  
- BAAI/bge-small-en-v1.5 embeddings  
- Qdrant Cloud (vector database)  
- Gemini API with Groq API fallback for validation and summaries  

### Frontend  
![React](https://img.shields.io/badge/React-Frontend-blue)  ![Netlify](https://img.shields.io/badge/Netlify-Hosting-brightgreen)  

- React  
- Hosted on Netlify  

### Deployment  
![Docker](https://img.shields.io/badge/Docker-Containerization-blue)  ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-black)  

- Docker Compose  
- GitHub Actions CI/CD pipeline  

## How It Works

1. User query is converted into embeddings  
2. Qdrant performs semantic search  
3. Relevant hadiths are retrieved  
4. Gemini API validates and summarizes results  
5. Groq API acts as fallback if needed  

## Features

- Semantic search using embeddings  
- Focused dataset limited to Sahih Bukhari  
- Validation layer for improved reliability  
- Concise summaries for better readability  
- Clean and responsive frontend  

## Future Work

- Support for additional hadith collections  
- Improved ranking and filtering  
- Multilingual support  

## Conclusion

This project demonstrates a practical use of RAG for improving access to religious texts by combining semantic retrieval with language model validation.
