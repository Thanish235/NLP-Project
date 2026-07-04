AI Research Paper Assistant (NLP Project)

An end-to-end NLP pipeline that  **semantically searches, summarizes, and extracts structured entities** from a large collection of Machine Learning research papers (arXiv abstracts). Instead of just keyword-matching titles, this project understands the *meaning* of a query and returns relevant papers along with an auto-generated summary, extracted keywords, and named entities like models, datasets, and metrics.

---

## What This Project Does

Searching through thousands of research papers manually is slow. This project builds a mini "research assistant" that:

1. **Understands query semantically** — not just keyword matching, but actual meaning (e.g., "medical imaging with deep learning" correctly matches papers even if they use different wording).
2. **Finds the most relevant papers instantly** using vector similarity search.
3. **Summarizes** each result so you don't have to read the full abstract.
4. **Extracts keywords** to quickly gauge what a paper is about.
5. **Identifies technical entities** — which models, datasets, frameworks, and metrics a paper uses/mentions — using a custom Named Entity Recognition (NER) pipeline.
6. **Expands your search query using an LLM** to catch related terms and synonyms you might not have typed.

---

## How It Works (Pipeline Overview)

```
Raw ML Papers (arXiv dataset)
        │
        ▼
Text Preprocessing (title + abstract merged & cleaned)
        │
        ▼
Sentence Embeddings (Sentence-Transformers: all-MiniLM-L6-v2)
        │
        ▼
Vector Index (FAISS) ──► enables fast similarity search
        │
        ▼
User Query ──► Query Expansion (LLM via Groq) ──► Embedded & Searched
        │
        ▼
Top-K Matching Papers
        │
        ├──► Summarization (BART)
        ├──► Keyword Extraction (KeyBERT)
        └──► Named Entity Recognition (Hybrid: Transformer + Rules)
        │
        ▼
   Final Results (with summary, keywords & entities)
```

---

## Key Features

| Feature | Description |
|---|---|
| **Semantic Search** | Finds papers based on meaning, not just exact keyword overlap, using sentence embeddings + FAISS. |
| **Automatic Summarization** | Uses `facebook/bart-large-cnn` to generate short summaries of long abstracts. |
| **Keyword Extraction** | Uses KeyBERT to surface the most representative keyphrases from each abstract. |
| **Hybrid Named Entity Recognition (NER)** | Combines a pretrained transformer NER model (`dslim/bert-base-NER`) with custom dictionary + regex rules to detect domain-specific entities that general NER models miss — e.g., model names (BERT, ResNet50, YOLOv8), datasets (ImageNet, COCO), frameworks (PyTorch, TensorFlow), and metrics (F1, BLEU, IoU). |
| **LLM-Powered Query Expansion** | Uses an LLM (Llama-3.3 via Groq API) to expand a user's search query with related concepts, synonyms, and expanded acronyms — improving retrieval quality. |
| **Caching** | Embeddings, FAISS index, and per-paper NER results are all cached to disk so re-running the notebook doesn't redo expensive computation. |
| **Batched Processing** | NER runs in batches across the dataset rather than one paper at a time, making it feasible to process 15,000+ papers efficiently. |

---

## Tech Stack

- **Language:** Python
- **Embeddings:** [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector Search:** [FAISS](https://github.com/facebookresearch/faiss) (Facebook AI Similarity Search)
- **Summarization:** [HuggingFace Transformers](https://huggingface.co/) (`facebook/bart-large-cnn`)
- **Keyword Extraction:** [KeyBERT](https://github.com/MaartenGr/KeyBERT)
- **NER:** HuggingFace Transformers (`dslim/bert-base-NER`) + custom rule-based/regex extraction
- **LLM Query Expansion:** [Groq API](https://groq.com/) (Llama-3.3-70B)
- **Data:** [`CShorten/ML-ArXiv-Papers`](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers) dataset (via HuggingFace `datasets`)
- **Data Handling:** Pandas, NumPy
- **Environment:** Google Colab (with Google Drive used for persistent storage of models/embeddings/cache)

---

##  Example Output

```
Search results for: "Deep learning in medical imaging"

Convolutional Neural Networks for Medical Image Analysis: Full Training                                           │
│   or Fine Tuning?                                                                                               │
│                                                                                                                 │
│   Training a deep convolutional neural network (CNN) from scratch is difficult                                  │
│ because it requires a large amount of labeled training data and a great deal of                                 │
│ expertise to ensure proper convergence. A promising alternative is to fine-tune                                 │
│ a CNN that has been pre-trained using, for instance, a large set of labeled                                     │
│ natural images. However, the substantial differences between natural and                                        │
│ medical images may advise against such knowledge transfer. In this paper, we                                    │
│ seek to answer the following centra...                                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Summary: Training a deep convolutional neural network from scratch is difficult because it requires a large amount 
of labeled training data. A promising alternative is to fine-tune a CNN that has been pre-trained using, for 
instance, a large set of labeled natural images.

Keywords: trained cnns fine, cnn adequate fine, training deep cnn, cnns sufficient fine, cnn pre trained

                                       Query-Level Entities (LLM Expansion)                                        
                                                                                                                   
  Category                     Entities                                                                            
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 
  Models                       Convolutional Neural Networks (CNNs), Recurrent Neural Networks (RNNs),             
                               Autoencoders, Generative Adversarial Networks (GANs), U-Net                         
  Tasks                        Image Classification, Object Detection, Segmentation, Registration, Denoising       
  Datasets                     ImageNet, CIFAR-10, MNIST, National Lung Screening Trial (NLST), Cancer Genome      
                               Atlas (TCGA)                                                                        
  Metrics                      Accuracy, Precision, Recall, F1 Score, Mean Squared Error (MSE), Peak               
                               Signal-to-Noise Ratio (PSNR)                                                        
  Frameworks                   TensorFlow, PyTorch, Keras, OpenCV                                                  
  Libraries                    scikit-image, ITK-SNAP, 3D Slicer                                                   
  Programming Languages        Python, R, MATLAB                                                                   
  Hardware                     GPU (Graphics Processing Unit), TPU (Tensor Processing Unit), CPU (Central          
                               Processing Unit)                                                                    
  Organizations                National Institutes of Health (NIH), American College of Radiology (ACR), Society   
                               of Photo-Optical Instrumentation Engineers (SPIE)                                   
  Important Keywords           Computer Vision, Machine Learning, Radiology, Pathology, Healthcare                 
  Related Concepts             Computer-Aided Detection (CAD), Computer-Aided Diagnosis (CADx), Medical Image      
                               Analysis, Biomedical Imaging                                                        
  Synonyms                     Medical Image Processing, Biomedical Image Analysis                                 
  Expanded Forms of Acronyms   {'CNN': 'Convolutional Neural Network', 'GAN': 'Generative Adversarial Network',    
                               'NLST': 'National Lung Screening Trial', 'TCGA': 'The Cancer Genome Atlas'}         
                                                                                                                   
               Paper-Level Entities (NER)               
                                                        
  Category              Entities                        
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 
  Models                cnn                             
  Organizations         ##al Neural Networks, CNN, Con  
  Miscellaneous         Image Analysis                  
  Possible_New_Models   CNNs                 
```
