#!/usr/bin/env python3
"""
Credit Card Statement PDF Parser using Ollama
Extracts transactions from credit card statement PDFs and saves them to CSV
"""

import os
import sys
import json
import csv
import re
from datetime import datetime
from pathlib import Path
import argparse

import PyPDF2
import requests
import pandas as pd


class CreditCardParser:
    def __init__(self, ollama_model="llama3.1", ollama_url="http://localhost:11434"):
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url

    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return None

    def call_ollama(self, prompt, text):
        """Send request to Ollama API"""
        try:
            payload = {
                "model": self.ollama_model,
                "prompt": f"CREDIT CARD STATEMENT TEXT:\n{text}\n\n{prompt}\n\n",
                "stream": False
            }

            print(payload["prompt"])

            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=300  # 5 minute timeout
            )

            if response.status_code == 200:
                return response.json()['response']
            else:
                print(f"Ollama API error: {response.json()} {response.status_code}")
                return None

        except requests.exceptions.RequestException as e:
            print(f"Error connecting to Ollama: {e}")
            print("Make sure Ollama is running on localhost:11434")
            return None

    def parse_transactions(self, pdf_text):
        """Use Ollama to parse transactions from PDF text"""
        prompt = """You are an expert at parsing credit card statements. 
Extract ALL transactions from the credit card statement text provided below.

For each transaction, extract:
- Date (in YYYY-MM-DD format)
- Description/Merchant name
- Amount
- Category (must be Food, Shopping, Rent, Transportation, or Other)

Return ONLY a valid JSON array with this exact structure:
[
  {
    "date": "YYYY-MM-DD",
    "description": "merchant or transaction description",
    "amount": 123.45,
    "category": "category name"
  }
]

Important rules:
1. Return ONLY valid JSON, no other text
2. Convert all dates to YYYY-MM-DD format
3. Clean up merchant names (remove extra spaces, codes)
4. If you can't find transactions, return an empty array []

Do not include account balances, fees that aren't transactions, or summary information.
Only include actual purchase/payment transactions."""

        print("Sending PDF text to Ollama for parsing...")
        response = self.call_ollama(prompt, pdf_text)

        if not response:
            return []

        try:
            # Clean up the response to extract JSON
            response = response.strip()
            print(response)

            # Find JSON array in response
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1

            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                transactions = json.loads(json_str)
                return transactions
            else:
                print("No JSON array found in response")
                return []

        except json.JSONDecodeError as e:
            print(f"Error parsing JSON response: {e}")
            print(f"Raw response: {response[:500]}...")
            return []

    def save_to_csv(self, transactions, output_path):
        """Save transactions to CSV file"""
        if not transactions:
            print("No transactions to save")
            return

        try:
            df = pd.DataFrame(transactions)

            # Ensure proper column order
            columns = ['date', 'description', 'amount', 'category']
            df = df.reindex(columns=columns)

            # Sort by date
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df['date'] = df['date'].dt.strftime('%Y-%m-%d')

            df.to_csv(output_path, index=False)
            print(f"Saved {len(transactions)} transactions to {output_path}")

            # Print summary
            print("\nTransaction Summary:")
            print(f"Total transactions: {len(transactions)}")
            print(f"Total charges: ${abs(df[df['amount'] < 0]['amount'].sum()):.2f}")
            if (df['amount'] > 0).any():
                print(f"Total credits: ${df[df['amount'] > 0]['amount'].sum():.2f}")

        except Exception as e:
            print(f"Error saving to CSV: {e}")

    def process_pdf(self, pdf_path, output_path=None):
        """Main processing function"""
        if not os.path.exists(pdf_path):
            print(f"PDF file not found: {pdf_path}")
            return

        # Set default output path
        if not output_path:
            pdf_name = Path(pdf_path).stem
            output_path = f"{pdf_name}_transactions.csv"

        print(f"Processing PDF: {pdf_path}")

        # Extract text from PDF
        pdf_text = self.extract_text_from_pdf(pdf_path)
        if not pdf_text:
            return

        print(f"Extracted {len(pdf_text)} characters from PDF")

        # Parse transactions using Ollama
        transactions = self.parse_transactions(pdf_text)

        if transactions:
            # Save to CSV
            self.save_to_csv(transactions, output_path)
        else:
            print("No transactions found or parsing failed")


def main():
    parser = argparse.ArgumentParser(description='Parse credit card statement PDFs using Ollama')
    parser.add_argument('pdf_path', help='Path to the credit card statement PDF')
    parser.add_argument('-o', '--output', help='Output CSV file path')
    parser.add_argument('-m', '--model', default='llama3.2:3b',
                        help='Ollama model to use (default: llama3.1)')
    parser.add_argument('--ollama-url', default='http://localhost:11434',
                        help='Ollama server URL (default: http://localhost:11434)')

    args = parser.parse_args()

    # Initialize parser
    parser = CreditCardParser(
        ollama_model=args.model,
        ollama_url=args.ollama_url
    )

    # Process PDF
    parser.process_pdf(args.pdf_path, args.output)


if __name__ == "__main__":
    main()
