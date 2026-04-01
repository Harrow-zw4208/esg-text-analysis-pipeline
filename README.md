# ESG Text Analysis Pipeline

A hybrid framework for ESG disclosure analysis combining LLM-based extraction, lexicon-based metrics, and embedding-based sentiment modeling.

## Problem

Corporate annual reports contain substantial ESG-related information, but such content is typically unstructured, dispersed, and not explicitly labeled.

This makes systematic ESG analysis difficult, as relevant information must first be identified and extracted from general-purpose financial and narrative disclosures.

This project aims to construct a structured ESG text analysis pipeline that:
- extracts ESG-related content from annual reports using LLM-based filtering
- organizes and summarizes ESG information
- constructs quantitative indicators for ESG intensity, risk, and disclosure patterns

The goal is to improve the scalability and interpretability of ESG analysis by integrating AI-based text processing with interpretable measurement methods.

## Method Overview

The pipeline consists of four stages:

1. Preprocessing  
   PDF → JSON → JSONL  
   (noise removal, segmentation, metadata extraction)

2. LLM-based ESG Extraction  
   - chunking long documents  
   - ESG relevance filtering  
   - structured ESG report generation  

3. Lexicon-based Metrics  
   - ESG intensity (E/S/G frequency)  
   - ESG risk (negative polarity terms)  
   - Greenwashing proxy (commitment vs action ratio)

4. Representation Learning (Experimental)  
   - ESG-specific Word2Vec training  
   - sentiment axis construction  
   - polarity scoring via embedding projection

## Key Contributions

- Integration of LLM-based semantic filtering with interpretable NLP metrics
- ESG-specific embedding space with sentiment axis construction
- Modular pipeline design combining rule-based, LLM-based, and representation learning approaches

## Project Structure

- `agents/` — modular pipeline components (preprocessing, LLM, NLP, BERT)
- `controller/` — pipeline orchestration
- `PolarWord2Vec/` — ESG-specific embedding and sentiment modeling
- `utils/` — shared utilities

See `structure.txt` for detailed module descriptions.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Configuration:
```bash
cp .env.example .env
```

Run the pipeline via the main controller:
```bash
python controller/main_controller.py
```

## Project Status

- Core pipeline: implemented
- LLM-based ESG extraction: implemented
- Lexicon-based metrics: implemented
- ESG-BERT: training pipeline prepared, pending compute resources

## Limitations

- Lexicon-based methods ignore context and may misclassify negations
- Substring-based matching is used for Chinese text due to the lack of explicit word boundaries.  
  While this improves recall for ESG-related expressions, it may introduce noise compared to token-level matching  
- LLM outputs depend on prompt design and API behavior
- No large-scale labeled dataset for quantitative evaluation yet

## Future Work

- Contextual sentiment modeling using ESG-BERT
- Improved token-level matching for Chinese text to reduce noise while preserving recall
- Robust evaluation against labeled ESG datasets
- Improved alignment between lexicon and embedding-based methods