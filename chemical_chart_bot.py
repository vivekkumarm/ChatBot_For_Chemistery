import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import re
import json
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")


class ChemicalChartBot:
    def __init__(self):
        """Initialize the Chemical Chart Bot with Llama model and chemical data"""
        self.setup_model()
        self.setup_chemical_data()

    def setup_model(self):
        """Setup Llama model from Hugging Face"""
        try:
            # Using a smaller, efficient model for demonstration deepseek-ai/DeepSeek-V3.1-Base meta-llama/Llama-3.3-70B-Instruct
            model_name = "meta-llama/Llama-2-7b-chat-hf"
            # For production, use: "meta-llama/Llama-2-7b-chat-hf" (requires authentication)

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left', truncation=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )

            # Create text generation pipeline
            self.llm_pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_length=512,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to a simpler pipeline
            self.llm_pipeline = pipeline("text-generation", model="gpt2")

    def setup_chemical_data(self):
        """Setup chemical database with common elements and compounds"""
        self.periodic_table = {
            'H': {'name': 'Hydrogen', 'atomic_number': 1, 'atomic_mass': 1.008, 'group': 1, 'period': 1},
            'He': {'name': 'Helium', 'atomic_number': 2, 'atomic_mass': 4.003, 'group': 18, 'period': 1},
            'Li': {'name': 'Lithium', 'atomic_number': 3, 'atomic_mass': 6.941, 'group': 1, 'period': 2},
            'Be': {'name': 'Beryllium', 'atomic_number': 4, 'atomic_mass': 9.012, 'group': 2, 'period': 2},
            'B': {'name': 'Boron', 'atomic_number': 5, 'atomic_mass': 10.811, 'group': 13, 'period': 2},
            'C': {'name': 'Carbon', 'atomic_number': 6, 'atomic_mass': 12.011, 'group': 14, 'period': 2},
            'N': {'name': 'Nitrogen', 'atomic_number': 7, 'atomic_mass': 14.007, 'group': 15, 'period': 2},
            'O': {'name': 'Oxygen', 'atomic_number': 8, 'atomic_mass': 15.999, 'group': 16, 'period': 2},
            'F': {'name': 'Fluorine', 'atomic_number': 9, 'atomic_mass': 18.998, 'group': 17, 'period': 2},
            'Ne': {'name': 'Neon', 'atomic_number': 10, 'atomic_mass': 20.180, 'group': 18, 'period': 2},
            'Na': {'name': 'Sodium', 'atomic_number': 11, 'atomic_mass': 22.990, 'group': 1, 'period': 3},
            'Mg': {'name': 'Magnesium', 'atomic_number': 12, 'atomic_mass': 24.305, 'group': 2, 'period': 3},
            'Al': {'name': 'Aluminum', 'atomic_number': 13, 'atomic_mass': 26.982, 'group': 13, 'period': 3},
            'Si': {'name': 'Silicon', 'atomic_number': 14, 'atomic_mass': 28.086, 'group': 14, 'period': 3},
            'P': {'name': 'Phosphorus', 'atomic_number': 15, 'atomic_mass': 30.974, 'group': 15, 'period': 3},
            'S': {'name': 'Sulfur', 'atomic_number': 16, 'atomic_mass': 32.065, 'group': 16, 'period': 3},
            'Cl': {'name': 'Chlorine', 'atomic_number': 17, 'atomic_mass': 35.453, 'group': 17, 'period': 3},
            'Ar': {'name': 'Argon', 'atomic_number': 18, 'atomic_mass': 39.948, 'group': 18, 'period': 3},
        }

        self.common_compounds = {
            'H2O': {'name': 'Water', 'molecular_weight': 18.015, 'formula': 'H2O'},
            'CO2': {'name': 'Carbon Dioxide', 'molecular_weight': 44.010, 'formula': 'CO2'},
            'NH3': {'name': 'Ammonia', 'molecular_weight': 17.031, 'formula': 'NH3'},
            'CH4': {'name': 'Methane', 'molecular_weight': 16.043, 'formula': 'CH4'},
            'NaCl': {'name': 'Sodium Chloride', 'molecular_weight': 58.443, 'formula': 'NaCl'},
            'HCl': {'name': 'Hydrochloric Acid', 'molecular_weight': 36.458, 'formula': 'HCl'},
            'H2SO4': {'name': 'Sulfuric Acid', 'molecular_weight': 98.079, 'formula': 'H2SO4'},
        }

    def generate_llama_response(self, query: str, context: str = "") -> str:
        """Generate response using Llama model"""
        try:
            # Create a chemistry-focused prompt
            prompt = f"""You are a chemistry expert assistant. Answer the following chemistry question clearly and accurately.

Context: {context}
Question: {query}

Answer:"""

            # Generate response
            response = self.llm_pipeline(
                prompt,
                max_length=len(prompt.split()) + 150,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

            # Extract the generated text
            generated_text = response[0]['generated_text']
            answer = generated_text[len(prompt):].strip()

            # Clean up the response
            answer = re.sub(r'\n+', ' ', answer)
            answer = answer.split('Question:')[0].strip()

            return answer if answer else "I need more information to provide a complete answer to your chemistry question."

        except Exception as e:
            return f"I apologize, but I encountered an error processing your question: {str(e)}"

    def create_periodic_table_chart(self) -> go.Figure:
        """Create an interactive periodic table visualization"""
        elements = list(self.periodic_table.keys())
        atomic_numbers = [self.periodic_table[el]['atomic_number'] for el in elements]
        names = [self.periodic_table[el]['name'] for el in elements]
        groups = [self.periodic_table[el]['group'] for el in elements]
        periods = [self.periodic_table[el]['period'] for el in elements]
        atomic_masses = [self.periodic_table[el]['atomic_mass'] for el in elements]

        fig = go.Figure()

        # Create scatter plot for periodic table
        fig.add_trace(go.Scatter(
            x=groups,
            y=periods,
            mode='markers+text',
            marker=dict(
                size=30,
                color=atomic_numbers,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Atomic Number")
            ),
            text=elements,
            textposition="middle center",
            textfont=dict(color="white", size=12),
            hovertemplate="<b>%{text}</b><br>" +
                          "Name: " + np.array(names)[np.arange(len(elements))] + "<br>" +
                          "Atomic Number: %{marker.color}<br>" +
                          "Group: %{x}<br>" +
                          "Period: %{y}<br>" +
                          "<extra></extra>",
            name="Elements"
        ))

        fig.update_layout(
            title="Interactive Periodic Table",
            xaxis_title="Group",
            yaxis_title="Period",
            showlegend=False,
            height=500,
            yaxis=dict(autorange="reversed")
        )

        return fig

    def create_atomic_mass_chart(self) -> go.Figure:
        """Create atomic mass comparison chart"""
        elements = list(self.periodic_table.keys())
        masses = [self.periodic_table[el]['atomic_mass'] for el in elements]
        names = [self.periodic_table[el]['name'] for el in elements]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=elements,
            y=masses,
            text=[f"{mass:.3f}" for mass in masses],
            textposition='auto',
            hovertemplate="<b>%{x}</b><br>" +
                          "Name: " + np.array(names) + "<br>" +
                          "Atomic Mass: %{y:.3f}<br>" +
                          "<extra></extra>",
            marker_color='lightblue'
        ))

        fig.update_layout(
            title="Atomic Mass Comparison",
            xaxis_title="Element Symbol",
            yaxis_title="Atomic Mass (u)",
            height=400
        )

        return fig

    def create_molecular_weight_chart(self) -> go.Figure:
        """Create molecular weight comparison for common compounds"""
        compounds = list(self.common_compounds.keys())
        weights = [self.common_compounds[comp]['molecular_weight'] for comp in compounds]
        names = [self.common_compounds[comp]['name'] for comp in compounds]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=compounds,
            y=weights,
            text=[f"{weight:.3f}" for weight in weights],
            textposition='auto',
            hovertemplate="<b>%{x}</b><br>" +
                          "Name: " + np.array(names) + "<br>" +
                          "Molecular Weight: %{y:.3f} g/mol<br>" +
                          "<extra></extra>",
            marker_color='lightcoral'
        ))

        fig.update_layout(
            title="Molecular Weight of Common Compounds",
            xaxis_title="Chemical Formula",
            yaxis_title="Molecular Weight (g/mol)",
            height=400
        )

        return fig

    def analyze_chemical_query(self, query: str) -> Tuple[str, Optional[go.Figure]]:
        """Analyze chemical query and provide response with optional chart"""
        query_lower = query.lower()
        chart = None

        # Determine if query needs a specific chart
        if any(keyword in query_lower for keyword in ['periodic table', 'elements', 'groups', 'periods']):
            chart = self.create_periodic_table_chart()
            context = "Periodic table with elements organized by groups and periods."
        elif any(keyword in query_lower for keyword in ['atomic mass', 'atomic weight', 'mass comparison']):
            chart = self.create_atomic_mass_chart()
            context = "Atomic masses of elements in the periodic table."
        elif any(keyword in query_lower for keyword in ['molecular weight', 'compound', 'molecules']):
            chart = self.create_molecular_weight_chart()
            context = "Molecular weights of common chemical compounds."
        else:
            context = "General chemistry knowledge including periodic table and common compounds."

        # Check if query is about a specific element
        for symbol, data in self.periodic_table.items():
            if symbol.lower() in query_lower or data['name'].lower() in query_lower:
                context += f" Information about {data['name']} ({symbol}): atomic number {data['atomic_number']}, atomic mass {data['atomic_mass']}, group {data['group']}, period {data['period']}."
                break

        # Check if query is about a specific compound
        for formula, data in self.common_compounds.items():
            if formula.lower() in query_lower or data['name'].lower() in query_lower:
                context += f" Information about {data['name']} ({formula}): molecular weight {data['molecular_weight']} g/mol."
                break

        # Generate response using Llama
        response = self.generate_llama_response(query, context)

        return response, chart


def create_gradio_interface():
    """Create the Gradio interface for the Chemical Chart Bot"""
    bot = ChemicalChartBot()

    def chat_with_bot(message, history):
        """Handle chat interaction"""
        if history is None:
            history = []
        response, chart = bot.analyze_chemical_query(message)
        history = history + [[message, response]]
        return history, "", chart

    def create_periodic_table():
        """Create periodic table chart"""
        return bot.create_periodic_table_chart()

    def create_mass_chart():
        """Create atomic mass chart"""
        return bot.create_atomic_mass_chart()

    def create_compound_chart():
        """Create molecular weight chart"""
        return bot.create_molecular_weight_chart()

    def clear_chat():
        """Clear chat history"""
        return [], ""

    # Check Gradio version and create appropriate interface
    try:
        # For Gradio 3.0+ (with Blocks)
        with gr.Blocks(title="Chemical Chart Bot") as interface:
            gr.Markdown("""
            # 🧪 Chemical Chart Bot with Llama AI

            Ask me anything about chemistry! I can help with:
            - Element properties and periodic table information
            - Molecular weights and compound data  
            - Chemical reactions and equations
            - Interactive charts and visualizations

            **Example questions:**
            - "Show me the periodic table"
            - "What is the atomic mass of carbon?"
            - "Compare molecular weights of common compounds"
            - "Tell me about hydrogen bonding"
            """)

            with gr.Tab("💬 Chat with Chemical Bot"):
                with gr.Row():
                    with gr.Column(scale=2):
                        chatbot = gr.Chatbot(label="Chemical Chat Bot")

                        msg = gr.Textbox(
                            label="Ask a chemistry question:",
                            placeholder="e.g., 'What is the molecular weight of water?' or 'Show me atomic masses'",
                            lines=2
                        )

                        with gr.Row():
                            submit_btn = gr.Button("Send", variant="primary")
                            clear_btn = gr.Button("Clear Chat")

                    with gr.Column(scale=1):
                        chart_output = gr.Plot(label="Chemical Charts")

            with gr.Tab("📊 Quick Charts"):
                gr.Markdown("### Generate common chemical charts instantly")

                with gr.Row():
                    periodic_btn = gr.Button("🔬 Periodic Table")
                    mass_btn = gr.Button("⚖️ Atomic Masses")
                    compound_btn = gr.Button("🧪 Molecular Weights")

                quick_chart_output = gr.Plot(label="Chemical Visualization")

            with gr.Tab("ℹ️ About"):
                gr.Markdown("""
                ## About Chemical Chart Bot

                This bot combines the power of:
                - **Llama AI Model**: For natural language understanding and chemistry knowledge
                - **Hugging Face Transformers**: For AI model integration
                - **Plotly**: For interactive chemical visualizations
                - **Gradio**: For the user interface

                ### Features:
                - Interactive periodic table
                - Atomic mass comparisons
                - Molecular weight analysis
                - AI-powered chemistry Q&A
                - Real-time chart generation

                ### Usage Tips:
                - Ask specific questions about elements or compounds
                - Request charts by mentioning keywords like "show", "chart", "compare"
                - Use chemical formulas (H2O, CO2, etc.) or element names
                """)

            # Event handlers
            msg.submit(chat_with_bot, inputs=[msg, chatbot], outputs=[chatbot, msg, chart_output])
            submit_btn.click(chat_with_bot, inputs=[msg, chatbot], outputs=[chatbot, msg, chart_output])
            clear_btn.click(clear_chat, outputs=[chatbot, msg])

            periodic_btn.click(create_periodic_table, outputs=quick_chart_output)
            mass_btn.click(create_mass_chart, outputs=quick_chart_output)
            compound_btn.click(create_compound_chart, outputs=quick_chart_output)

        return interface

    except AttributeError:
        # For older Gradio versions (without Blocks)
        print("Using older Gradio version - creating simple interface")

        def simple_chat_interface(message):
            """Simple chat interface for older Gradio versions"""
            response, chart = bot.analyze_chemical_query(message)
            return response, chart

        # Create simple interface
        interface = gr.Interface(
            fn=simple_chat_interface,
            inputs=[
                gr.Textbox(
                    label="Ask a chemistry question:",
                    placeholder="e.g., 'What is the molecular weight of water?'",
                    lines=3
                )
            ],
            outputs=[
                gr.Textbox(label="AI Response", lines=5),
                gr.Plot(label="Chemical Chart")
            ],
            title="🧪 Chemical Chart Bot with Llama AI",
            description="""
            Ask me anything about chemistry! I can help with element properties, 
            molecular weights, chemical reactions, and create interactive visualizations.

            Try asking: "Show me the periodic table" or "What is the atomic mass of carbon?"
            """,
            examples=[
                ["Show me the periodic table"],
                ["What is the atomic mass of carbon?"],
                ["Compare molecular weights of H2O and CO2"],
                ["Tell me about oxygen"],
                ["Show atomic masses of elements"]
            ]
        )

        return interface


if __name__ == "__main__":
    # Create and launch the interface
    app = create_gradio_interface()

    # Launch with sharing enabled (set share=False for local only)
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # Set to False if you don't want a public link
        debug=True
    )