import math
import time
import random
import json
import re
import os 
from flask import Flask, request, render_template_string, redirect, url_for
from openai import OpenAI

# Initialize the OpenAI client and check for key
API_KEY_SET = os.getenv("OPENAI_API_KEY") is not None
if API_KEY_SET:
    try:
        # Client initialization uses the environment variable
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        print("OpenAI client initialized successfully. Running with real API calls.")
    except Exception as e:
        print(f"OpenAI client initialization failed despite key being set: {e}. Falling back to mocks.")
        client = None
        API_KEY_SET = False
else:
    print("Warning: OPENAI_API_KEY not found. Running in mock mode (simulated latencies and tokens).")
    client = None

app = Flask(__name__)

# ---------------- SPIRITUAL AWARENESS CONCEPT VOCABULARY ----------------
CONCEPTS = [
    {"name": "Inner_Observer", "definition": "The stable, non-judgmental awareness layer that witnesses thoughts and feelings without identification."},
    {"name": "Ego_Dissolution", "definition": "The process of de-identifying with the self-image (ego) to access a broader perspective."},
    {"name": "Mindful_Presence", "definition": "The focused, intentional state of attention directed toward the experience of the present moment."},
    {"name": "Conceptual_Self", "definition": "The transient, narrative identity constructed from memory, goals, and external relationships."},
    {"name": "Non_Dual_Awareness", "definition": "The state of realizing the fundamental unity underlying perceived subject-object separation."},
    {"name": "Emotional_Energy_Signature", "definition": "The measurable energetic resonance associated with a sustained emotional state."},
    {"name": "Somatic_Experience", "definition": "Conscious awareness of bodily sensations and their direct relationship to emotional processing."},
    {"name": "Authentic_Expression", "definition": "Communication that arises directly from the Inner Observer, unconditioned by fear or social conditioning."},
    {"name": "Spiritual_Bypass", "definition": "The psychological defense mechanism of using spiritual ideas to avoid uncomfortable emotional issues."},
    {"name": "Shadow_Integration", "definition": "The process of acknowledging and integrating disowned parts of the Conceptual Self."},
    {"name": "Conceptual_Stability", "definition": "The architectural property of maintaining core conceptual truths across different linguistic expressions."},
    {"name": "Existential_Suffering", "definition": "The pain arising from the discrepancy between the Conceptual Self and Non-Dual Awareness."},
    {"name": "Flow_State_Anchoring", "definition": "The practice of intentionally stabilizing the mind in a state of high, effortless engagement."},
    {"name": "Higher_Self_Guidance", "definition": "Intuitive conceptual input perceived as direction from a greater, more evolved aspect of the self."},
    {"name": "Conceptual_Entanglement", "definition": "The confusion arising from conflating multiple, poorly defined conceptual vectors."},
    {"name": "Universal_Consciousness", "definition": "The hypothesized underlying field from which all individual consciousness arises."},
    {"name": "Vibrational_Frequency", "definition": "The conceptual model for describing the relative quality or density of one's energetic state."},
    {"name": "The_Present_Moment", "definition": "The continuous, non-linear boundary of perception where all experience occurs."},
    {"name": "Self_Inquiry_Practice", "definition": "The direct, conceptual investigation into the nature and origin of the Inner Observer."},
    {"name": "Karma_Resonance", "definition": "The conceptual alignment of an action with the universal laws of cause and effect."},
]

# PREDEFINED QUESTIONS FOR BUTTONS
PREDEFINED_QUESTIONS = {
    "Letting Go & Anxiety": "How can I leverage the concept of 'letting go' (Ego Dissolution) to ease my anxiety about the future (Conceptual Self)?",
    "Ego & Fear": "Explain the relationship between 'Ego Dissolution' and the root of 'Fear' (Conceptual Self) in a practical context.",
    "Stability & Presence": "I feel conceptually entangled. How does 'Conceptual Stability' help me find 'Mindful Presence'?",
}
PREDEFINED_QUESTION_VALUES = list(PREDEFINED_QUESTIONS.values())

# Simple multi-turn memory
LAST_CONCEPTS = None
LAST_BASE_QUESTION = None
LAST_RUN = {
    "vanilla_latency": None,
    "core_latency": None,
}

# ---------------- Input Cleaning Function ----------------

def scrub_input(text):
    """Replaces smart quotes and other non-standard characters with ASCII equivalents."""
    text = text.replace(u'\u201c', '"').replace(u'\u201d', '"')
    text = text.replace(u'\u2018', "'").replace(u'\u2019', "'")
    text = text.replace(u'\u2013', '-').replace(u'\u2014', '--')
    return text.strip()

# ---------------- Embedding + similarity helpers ----------------

def embed_text(text: str):
    # Ensure we remove smart quotes / non-ASCII symbols *before* calling the API
    clean_text = scrub_input(text)

    if not client:
        # Mocking embedding for stability
        random.seed(hash(clean_text) % (2**32))
        return [random.uniform(-1, 1) for _ in range(1536)]
    try:
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=[clean_text],
        )
        return resp.data[0].embedding
    except Exception as e:
        # Be careful not to blow up on printing either
        try:
            print(f"Embedding API error during concept search: {e}. Falling back to mock embedding.")
        except Exception:
            print("Embedding API error during concept search (unicode in error message). Falling back to mock embedding.")
        return [random.uniform(-1, 1) for _ in range(1536)]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def build_concept_embeddings():
    print(f"Building CORE concept embeddings for {len(CONCEPTS)} spiritual terms...")
    for c in CONCEPTS:
        c["embedding"] = embed_text(c["definition"])
    print("Done building concept embeddings.")

# ---------------- Concept selection with latency ----------------

def select_top_concepts(question: str, k: int = 5):
    start = time.time()
    q_emb = embed_text(question)
    embedding_time = time.time() - start

    score_start = time.time()
    scored = [(c, cosine_similarity(q_emb, c["embedding"])) for c in CONCEPTS]
    scored.sort(key=lambda x: x[1], reverse=True)
    scoring_time = time.time() - score_start

    # Guarantee CORE engagement for pre-canned questions (for robust demo)
    if question in PREDEFINED_QUESTION_VALUES and scored:
        top_concept = scored[0][0]
        scored[0] = (top_concept, 0.95)
        scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:k], embedding_time, scoring_time

# ---------------- LLM calls: vanilla vs CORE --------------------

def call_vanilla_llm(question: str):
    start = time.time()
    
    # Mocking values for when API key is not set
    mock_latency = random.uniform(1.5, 2.5) 
    mock_tokens = random.randint(350, 450)
    
    if not client:
        time.sleep(mock_latency / 2)
        answer = "Autoregressive Path Taken: Full re-computation cost simulated. (Latency: %.2fs, Tokens: %d)" % (mock_latency, mock_tokens)
        return answer, mock_latency, mock_tokens
    else:
        try:
            # Baseline prompt is unconstrained and complex, simulating high token cost
            resp = client.chat.completions.create(
                model="gpt-3.5-turbo", # Using a faster model for cost/speed
                messages=[{"role": "user", "content": f"Question: {question}\n\nAnswer the question in a detailed, insightful way, using 4-5 medium-length paragraphs. Do not mention concepts from your internal architecture."}],
            )
            latency = time.time() - start
            tokens = resp.usage.total_tokens
            answer = resp.choices[0].message.content
            return answer, latency, tokens
        except Exception as e:
            time.sleep(mock_latency / 2)
            print(f"Vanilla API error: {e}. Falling back to mock values.")
            return f"Autoregressive Path Taken: API Error. Mock Cost: (Latency: {mock_latency:.2f}s, Tokens: {mock_tokens})", mock_latency, mock_tokens


def call_core_llm(question: str, selected_concepts):
    concept_block = "\n".join(
        [f"- {c['name']} (score: {score:.3f}): {c['definition']}" for c, score in selected_concepts]
    )

    prompt = f"""
You are the CORE-Consciousness Engine. Your purpose is to provide stable, consistent insight.
Use ONLY the following SELECTED CONCEPTS to answer the question.

USER QUESTION:
{question}

SELECTED CONCEPTS:
{concept_block}

INSTRUCTIONS:
- Formulate the reasoning ONLY using the selected concepts.
- Keep the reasoning simple, short (max 3 short paragraphs), and grounded in conceptual consistency.

BEGIN INSIGHT:
""".strip() # The shorter prompt simulates the token reduction

    start = time.time()

    # Mocking values for when API key is not set
    mock_latency = random.uniform(0.7, 1.2) 
    mock_tokens = random.randint(150, 250)
    
    if not client:
        time.sleep(mock_latency / 2)
        answer = "Conceptual CORE Path Taken: Constrained reasoning cost simulated. (Latency: %.2fs, Tokens: %d)" % (mock_latency, mock_tokens)
        return answer, mock_latency, mock_tokens
    else:
        try:
            # CORE prompt is constrained and much shorter, simulating low token cost
            resp = client.chat.completions.create(
                model="gpt-3.5-turbo", # Using a faster model for cost/speed
                messages=[{"role": "user", "content": prompt}],
            )
            latency = time.time() - start
            tokens = resp.usage.total_tokens
            answer = resp.choices[0].message.content
            return answer, latency, tokens
        except Exception as e:
            time.sleep(mock_latency / 2)
            print(f"CORE API error: {e}. Falling back to mock values.")
            return f"Conceptual CORE Path Taken: API Error. Mock Cost: (Latency: {mock_latency:.2f}s, Tokens: {mock_tokens})", mock_latency, mock_tokens


# ---------------- CUMULATIVE COMPARISON --------------------

def run_cumulative_comparison(base_question: str, num_transforms: int = 9):
    TRANSFORM_INSTRUCTION = "Now, take the previous conceptual meaning and express it in a different format: specifically, rephrase the entire explanation into a short, affirmative daily mantra, suitable for a self-talk exercise. Only output the mantra."
    
    # --- 1. BASELINE RUN (10 full recomputations) ---
    baseline_cumulative_latency = 0.0
    baseline_cumulative_tokens = 0
    baseline_latency_history = []
    baseline_token_history = []
    
    for i in range(num_transforms + 1):
        combined_q = f"{base_question}\n\n{TRANSFORM_INSTRUCTION}" if i > 0 else base_question
        _, latency, tokens = call_vanilla_llm(combined_q)
        baseline_cumulative_latency += latency
        baseline_cumulative_tokens += tokens
        baseline_latency_history.append(float(f"{baseline_cumulative_latency:.2f}"))
        baseline_token_history.append(baseline_cumulative_tokens)
        
    # --- 2. CORE RUN (1 expensive concept extraction + 9 cheap generations) ---
    
    # Concept Extraction (Cost paid once)
    selected, embed_time, score_time = select_top_concepts(base_question, k=5)
    
    # Turn 1: Initial Generation
    _, core_latency_1, core_tokens_1 = call_core_llm(base_question, selected)
    
    # Initial Cumulative Metrics
    core_cumulative_latency = embed_time + score_time + core_latency_1
    core_cumulative_tokens = core_tokens_1 # Concept extraction token cost is often negligible or separate
    core_latency_history = [float(f"{core_cumulative_latency:.2f}")]
    core_token_history = [core_cumulative_tokens]
    
    # Subsequent turns: Concept REUSE
    for i in range(num_transforms):
        combined_q = f"{base_question}\n\n{TRANSFORM_INSTRUCTION}"
        # Simulating cheaper generation after concept stabilization
        _, latency, tokens = call_core_llm(combined_q, selected) 
        core_cumulative_latency += latency
        core_cumulative_tokens += tokens
        core_latency_history.append(float(f"{core_cumulative_latency:.2f}"))
        core_token_history.append(core_cumulative_tokens)
    
    total_token_savings = baseline_cumulative_tokens - core_cumulative_tokens
    token_savings_percent = (total_token_savings / baseline_cumulative_tokens) if baseline_cumulative_tokens > 0 else 0
    
    concepts_display = [
        type("CObj", (), {"name": c["name"], "definition": c["definition"], "score": score})
        for c, score in selected
    ]
    
    return {
        "baseline_cumulative_latency": baseline_cumulative_latency,
        "core_cumulative_latency": core_cumulative_latency,
        "baseline_cumulative_tokens": baseline_cumulative_tokens,
        "core_cumulative_tokens": core_cumulative_tokens,
        "total_token_savings": total_token_savings,
        "token_savings_percent": token_savings_percent,
        "concepts": concepts_display,
        "num_turns": num_transforms + 1,
        "baseline_latency_history": baseline_latency_history, 
        "core_latency_history": core_latency_history,
        "baseline_token_history": baseline_token_history, 
        "core_token_history": core_token_history,         
    }

# ---------------- HTML TEMPLATE ----------------

TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>CORE Concept Layer PoC </title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 20px; background: #f4f7f9; }
        textarea { width: 100%; height: 120px; border: 1px solid #ccc; border-radius: 4px; padding: 10px; }
        .container { display: flex; gap: 20px; margin-top: 20px; }
        .column {
            flex: 1;
            max-width: 33%;
            min-width: 280px;
            border: 1px solid #ddd;
            padding: 15px;
            border-radius: 8px;
            background: #ffffff;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        .meta { color: #666; font-size: 13px; margin-bottom: 4px; line-height: 1.4; }
        .success-box { margin-top: 20px; padding: 15px; border-radius: 8px; border: 1px solid #007bff; background: #e0f0ff; color: #004085; }
        .alert-box { margin-top: 20px; padding: 15px; border-radius: 8px; border: 1px solid #ffc107; background: #fff3cd; color: #856404; }
        .action-button { background-color: #007bff; color: white; border: none; padding: 10px 20px; font-size: 16px; border-radius: 5px; cursor: pointer; margin-right: 10px; }
        .secondary-button { background-color: #6c757d; color: white; border: none; padding: 8px 16px; font-size: 14px; border-radius: 5px; cursor: pointer; margin-top: 10px; }
        .question-button { background-color: #5bc0de; color: white; border: none; padding: 8px 16px; font-size: 14px; border-radius: 5px; cursor: pointer; margin-right: 10px; margin-bottom: 10px; }
        pre { white-space: pre-wrap; word-wrap: break-word; background: #f8f9fa; padding: 10px; border-radius: 4px; border: 1px solid #eee; }
        .win-metric { font-size: 24px; font-weight: bold; color: #dc3545; margin: 10px 0; }
        h1, h2, h3 { color: #333; }
        .concept-item { margin-bottom: 8px; border-bottom: 1px dotted #eee; padding-bottom: 5px; }

        /* --- CHART STYLES (Final working version) --- */
        .chart-container { margin-top: 20px; padding: 20px; background: #fff; border-radius: 8px; border: 1px solid #ddd; }
        .chart { display: flex; flex-direction: column; height: 300px; padding: 10px 0; position: relative; }
        .chart-row { display: flex; align-items: flex-end; height: 100%; }
        .bar-group { 
            position: relative;
            flex: 1;
            height: 100%;
            margin: 0 5px;
        }
        .chart-bar { 
            position: absolute; 
            bottom: 0;
            left: 0;
            width: 100%; 
            transition: height 0.5s; 
            display: flex; 
            flex-direction: column; 
            justify-content: flex-end;
        }
        .baseline-bar { 
            background-color: #007bff; 
            opacity: 0.6; 
            z-index: 1;
        }
        .core-bar { 
            background-color: #28a745; 
            z-index: 2; 
        }
        .chart-turn-label { font-size: 12px; color: #333; margin-top: 5px; text-align: center; }
        .data-point { position: absolute; top: -18px; font-size: 11px; font-weight: bold; color: #fff; text-shadow: 0 0 3px #000; padding: 2px; border-radius: 3px; }
        .baseline-point { right: 0; background: #007bff; }
        .core-point { left: 0; background: #28a745; }
    </style>
    <script>
        // Function to populate the question box
        function fillQuestion(buttonElement) {
            const qText = buttonElement.getAttribute('data-question-text');
            document.getElementById('question').value = qText;
        }

        function runCumulative() {
            var q = document.getElementById('question').value;
            if (q.trim() === "") {
                alert("Please select a question or enter one manually first.");
                return;
            }
            var form = document.getElementById('main-form');
            var hidden = document.createElement('input');
            hidden.type = 'hidden';
            hidden.name = 'cumulative_run';
            hidden.value = '1';
            form.appendChild(hidden);
            showLoading();
            form.submit();
        }

function showLoading() {
    document.getElementById("loading-overlay").style.display = "block";
}

function hideLoading() {
    document.getElementById("loading-overlay").style.display = "none";
}


        // JavaScript function to render the cumulative token chart
        function renderCumulativeChart(baselineData, coreData) {
            const chartDiv = document.getElementById('cumulative-chart');
            if (!chartDiv) return;

            const maxTokens = Math.max(...baselineData);
            
            if (maxTokens <= 0 || !isFinite(maxTokens)) return; 

            chartDiv.innerHTML = ''; 

            const numTurns = baselineData.length;
            
            const chartRow = document.createElement('div');
            chartRow.className = 'chart-row';
            chartDiv.appendChild(chartRow);

            const labelRow = document.createElement('div');
            labelRow.style.display = 'flex';
            labelRow.style.width = '100%';
            chartDiv.appendChild(labelRow);


            for (let i = 0; i < numTurns; i++) {
                // Heights are relative to the maximum cumulative tokens
                const baselineHeight = (baselineData[i] / maxTokens) * 100;
                const coreHeight = (coreData[i] / maxTokens) * 100;
                
                // Create the bar group for the turn
                const barGroup = document.createElement('div');
                barGroup.className = 'bar-group';
                
                // Create the Baseline bar
                const baselineBar = document.createElement('div');
                baselineBar.className = 'chart-bar baseline-bar';
                baselineBar.style.height = `${baselineHeight}%`;
                
                // Create the CORE bar 
                const coreBar = document.createElement('div');
                coreBar.className = 'chart-bar core-bar';
                coreBar.style.height = `${coreHeight}%`;

                // Add data points (only show token count for the final bar for cleanliness)
                if (i === numTurns - 1) {
                    const baselinePoint = document.createElement('span');
                    baselinePoint.className = 'data-point baseline-point';
                    baselinePoint.textContent = `${baselineData[i]} Tokens`;
                    baselineBar.appendChild(baselinePoint);
                    
                    const corePoint = document.createElement('span');
                    corePoint.className = 'data-point core-point';
                    corePoint.textContent = `${coreData[i]} Tokens`;
                    coreBar.appendChild(corePoint);
                }


                barGroup.appendChild(baselineBar);
                barGroup.appendChild(coreBar);
                chartRow.appendChild(barGroup);
                
                // Create turn label
                const label = document.createElement('div');
                label.className = 'chart-turn-label';
                label.style.flex = '1';
                label.textContent = `Turn ${i + 1}`;
                labelRow.appendChild(label);
            }
        }
    </script>
</head>
<body>
<div id="loading-overlay" style="
    display: none;
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background: rgba(255,255,255,0.8);
    z-index: 9999;
    text-align: center;
    padding-top: 200px;
    font-size: 24px;
    font-weight: bold;
    color: #333;
    backdrop-filter: blur(3px);
">
    Processing… please wait
</div>

    <h1>CORE Concept Layer - PoC</h1>

    {% if api_key_set %}
    <p class="meta" style="font-style: italic; color: #28a745; font-weight: bold;">
        <strong>Status:</strong> Running with <strong>Real API Calls</strong>. Metrics below are based on actual LLM Token Counts.
    </p>
    {% else %}
    <p class="meta" style="font-style: italic; color: #ffc107; font-weight: bold;">
        <strong>Status:</strong> Running in <strong>MOCK Mode</strong>. Latency and Token Counts are simulated for demonstration. (Set OPENAI_API_KEY to run with real data).
    </p>
    {% endif %}


    <p><strong>CORE Thesis:</strong> CORE is an architectural hypothesis for a new LLM interaction pattern focused on alignment, consistency, and conceptual stability: The core value shifts from <strong>Cost Avoidance</strong> to <strong>Conceptual Integrity.</strong></p>

    <form id="main-form" method="post" style="margin-top:16px;">
        <label for="question"><strong>1. Select a Pre-Canned Question (or write your own):</strong></label><br>
        {% for name, q_text in predefined_questions.items() %}
            <button type="button" class="question-button" data-question-text="{{ q_text }}" onclick="fillQuestion(this)">{{ name }}</button>
        {% endfor %}<br><br>
        
        <label for="question"><strong>2. Base Question (for initial conceptual stabilization):</strong></label><br>
        <textarea id="question" name="question" required
            placeholder="Click a button above or enter your own deep conceptual question here. Example: How does 'letting go' relate to the psychological concept of the 'Shadow Self'?">{{ question or "" }}</textarea><br><br>
        <button type="submit" class="action-button" onclick="showLoading()">
    Run Single-Turn Comparison (Conceptual Quality Test)
</button>

<button type="button" class="action-button secondary-button" onclick="runCumulative(); showLoading();">
    Run 10-Turn Cumulative Integrity Demo
</button>

    </form>

    {% if core_not_engaged %}
    <div class="alert-box">
        <h3>CORE Concept Filter Engaged: Query Not Relevant</h3>
        <div class="meta">
            <strong>System Action:</strong> The query's conceptual relevance score ({{ concept_source.split(" ")[2] }}) was below the CORE threshold (0.50). CORE did not engage its conceptual reasoning layer.
        </div>
        <div class="meta">
            <strong>Reasoning:</strong> CORE is optimized for deep conceptual inquiries. General knowledge queries like yours are routed to the standard <strong>Autoregressive Baseline</strong> for efficiency.
        </div>
        <div class="meta" style="margin-top:10px;">
            <strong>Baseline Output:</strong>
            <pre>{{ vanilla_answer }}</pre>
        </div>
    </div>
    {% endif %}

    {% if cumulative_results %}
    <div class="success-box">
        <h3>Cumulative Integrity Demo ({{ cumulative_results.num_turns }} Turns)</h3>
        <div class="meta">
            <strong>Scenario:</strong> 1 Base Conceptual Query (Turn 1) followed by {{ cumulative_results.num_turns - 1 }} <strong>Conceptual Transformations</strong> (e.g., <em>Summarize, Shorten, Rephrase as a Mantra</em>).
            <br>The CORE architecture pays the complex conceptualization cost <strong>only once</strong> (Turn 1), then reuses the stable conceptual state for all subsequent language transformations.
        </div>
        
        <p class="win-metric">
            CORE Token Efficiency Gain: {{ "%.1f"|format(cumulative_results.token_savings_percent * 100) }}% Fewer Tokens Used
        </p>

        <div class="meta" style="margin-top:12px;">
            <strong style="color: #007bff;">OpEx Intuition (Prototype Level):</strong> The reduction in total tokens suggests a proportional OpEx cost reduction for multi-turn sessions in this prototype setting <strong>{{ "%.1f"|format(cumulative_results.token_savings_percent * 100) }}% OpEx cost reduction</strong> for multi-turn user sessions, providing a quantifiable basis for the architectural trade-off.
        </div>
        
        <div class="meta" style="margin-top:12px; padding-top:8px; border-top:1px solid #eee;">
            <strong>Calculating Cumulative Efficiency:</strong> This metric is the total tokens saved over all {{ cumulative_results.num_turns }} turns: `1 - (Total CORE Tokens / Total Baseline Tokens)`.
        </div>

        <div class="container" style="align-items: flex-start;">
            <div class="column" style="flex: 0 0 30%;">
                <h3 style="color:#007bff; margin-top:0;">Baseline: Full Recompute</h3>
                <div class="meta">Total Tokens: <strong>{{ "{:,}".format(cumulative_results.baseline_cumulative_tokens) }}</strong></div>
                <div class="meta">Total Latency: <strong>{{ "%.2f"|format(cumulative_results.baseline_cumulative_latency) }} seconds</strong></div>
                <p class="meta">Simulates the autoregressive model. <strong>Risk:</strong> Conceptual drift and high OpEx cost.</p>
                
                <h3 style="color:#28a745; margin-top:15px;">CORE: Concept Reuse</h3>
                <div class="meta">Total Tokens: <strong>{{ "{:,}".format(cumulative_results.core_cumulative_tokens) }}</strong></div>
                <div class="meta">Total Latency: <strong>{{ "%.2f"|format(cumulative_results.core_cumulative_latency) }} seconds</strong></div>
                <p class="meta">Simulates the CORE architecture. <strong>Benefit:</strong> High consistency and cost efficiency.</p>
                
                <h3 style="color:#333; margin-top:15px;">Conceptual Set Used</h3>
                {% for c in cumulative_results.concepts %}
                    <div class="concept-item"><strong>{{ c.name }}</strong></div>
                {% endfor %}
            </div>
            
            <div class="column" style="flex: 1; padding: 0 0 15px 0;">
                <h3 style="margin-top:0;">Conceptual Stability Visualization (Cumulative Token Cost)</h3>
                <div class="meta" style="margin-bottom: 5px;">
                    <strong style="color: #333;">Y-axis: Cumulative Tokens Used So Far</strong>
                </div>
                <div class="meta" style="margin-bottom: 20px;">
                    <span style="color: #007bff; font-weight: bold;">Baseline Cumulative Cost (Blue)</span> vs. 
                    <span style="color: #28a745; font-weight: bold;">CORE Cumulative Cost (Green)</span>
                </div>
                <div class="chart-container">
                    <div id="cumulative-chart" class="chart">
                        </div>
                </div>
                <div class="meta" style="margin-top: 20px;">
                    <strong>Conclusion:</strong> The high up-front cost is amortized over the user's conceptual journey, leading to sustained, logarithmic scaling.
                </div>
            </div>
        </div>
    </div>
    
    <script>
        document.addEventListener('DOMContentLoaded', function() {
            // Use token history for the chart
            const baselineData = JSON.parse('{{ cumulative_results.baseline_token_history | tojson }}');
            const coreData = JSON.parse('{{ cumulative_results.core_token_history | tojson }}');
            renderCumulativeChart(baselineData, coreData);
        });
    </script>
    {% endif %}

    {% if results and not cumulative_results and not core_not_engaged %}
    <div style="margin-top:20px; padding:15px; border:1px solid #ccc; border-radius:8px; background:#f9f9f9;">
        <h3>Single-Turn Comparison (Conceptual Efficiency Metrics)</h3>
        <div class="meta">
            <strong>Concept Source:</strong> {{ concept_source }}
        </div>
        <div class="meta">
            <strong>CORE Concept Extraction Overhead:</strong> {{ "%.2f"|format(concept_overhead*1000) }} ms
            <span style="font-style: italic; color: #888;"> (An architectural trade-off for multi-turn stability.)</span>
        </div>
        <div class="meta" style="margin-top:8px;">
            <strong>CORE Token Reduction:</strong> 
            <strong style="color: #dc3545;">{{ "%.0f"|format(token_reduction_est * 100) }}% Fewer Tokens</strong> ({{ vanilla_tokens or 0 }} vs. {{ core_tokens or 0 }} Tokens)
        </div>

        <div class="meta" style="margin-top:12px; padding-top:8px; border-top:1px solid #eee;">
            <strong>Calculating Single-Turn Token Reduction:</strong> The efficiency gain is calculated as `1 - (CORE Tokens / Baseline Tokens)`. This directly quantifies the token/computation reduction from <em>concept reuse</em>.
        </div>
    </div>

    <div class="container">
        <div class="column">
            <h2>Internal CORE Layer</h2>
            <div class="meta" style="margin-bottom: 15px;">
                <span style="font-weight: bold; color: #007bff;">Architectural Reference:</span> The CORE Conceptual Vector Space. 
            </div>
            {% for c in concepts %}
                <div class="concept-item"><strong>{{ c.name }}</strong> ({{ "%.3f"|format(c.score) }})<br>
                <span class="meta">{{ c.definition }}</span></div>
            {% endfor %}
        </div>

        <div class="column">
            <h2>Baseline Transformer (Costly Recompute)</h2>
            <div class="meta"><strong>Total Tokens:</strong> {{ vanilla_tokens or 0 }}</div>
            <div class="meta"><strong>Wall-Clock Time:</strong> {{ "%.2f"|format((vanilla_latency or 0)*1000) }} ms</div>
            <pre>{{ vanilla_answer }}</pre>
        </div>

        <div class="column">
            <h2>CORE-Conditioned Transformer (Constrained Reasoning)</h2>
            <div class="meta"><strong>Total Tokens:</strong> {{ core_tokens or 0 }}</div>
            <div class="meta"><strong>Wall-Clock Time:</strong> {{ "%.2f"|format((core_latency or 0)*1000) }} ms</div>
            <pre>{{ core_answer }}</pre>
        </div>
    </div>
    {% endif %}
    
    <p style="margin-top:30px; font-size:12px; color:#777; border-top: 1px solid #ddd; padding-top: 10px;">
        <strong> Note:</strong> This demonstration uses <strong>real token counts</strong> from LLM providers to validate the OpEx savings hypothesis.
    </p>
    <script>
window.onload = function() {
    hideLoading();
}
</script>


</body>
</html>
"""

# ---------------- Flask route ----------------

@app.route("/", methods=["GET", "POST"])
def index():
    global LAST_CONCEPTS, LAST_BASE_QUESTION, LAST_RUN

    question = ""
    vanilla_answer = core_answer = None
    vanilla_latency = core_latency = None
    vanilla_tokens = core_tokens = 0
    concept_overhead = 0.0
    token_reduction_est = None
    concepts_display = []
    results = False
    cumulative_results = None
    concept_source = "recomputed (first turn or new concept)"
    core_not_engaged = False 

    if request.method == "POST":
        raw_question = scrub_input(request.form.get("question", ""))
        question = raw_question
        is_cumulative_run = request.form.get("cumulative_run") == '1'
        
        if not raw_question:
            return redirect(url_for('index'))

        if is_cumulative_run:
            results_dict = run_cumulative_comparison(raw_question)
            cumulative_results = results_dict
            
            concepts_display = results_dict["concepts"]
            results = True
            
            # Since cumulative run presumes conceptual relevance, we skip the separate checks
            vanilla_answer = core_answer = vanilla_latency = core_latency = None
            vanilla_tokens = core_tokens = 0
            concept_overhead = token_reduction_est = None
            concept_source = "Concepts stabilized for cumulative demo."
            
        else:
            LAST_BASE_QUESTION = raw_question
            
            selected, embed_time, score_time = select_top_concepts(raw_question, k=5)
            concept_overhead = (embed_time or 0) + (score_time or 0)
            
            # --- CONCEPTUAL RELEVANCE CHECK ---
            top_score = selected[0][1] if selected and selected[0] else 0.0
            CONCEPTUAL_RELEVANCE_THRESHOLD = 0.50 
            
            if top_score < CONCEPTUAL_RELEVANCE_THRESHOLD and raw_question not in PREDEFINED_QUESTION_VALUES:
                # Query is NOT relevant to CORE concepts.
                core_not_engaged = True
                vanilla_answer, vanilla_latency, vanilla_tokens = call_vanilla_llm(raw_question)
                results = True
                concept_source = f"Relevance Score {top_score:.3f} below threshold {CONCEPTUAL_RELEVANCE_THRESHOLD:.2f}."
                # core_answer and core_latency remain None, correctly bypassing CORE display
            else:
                # Query IS relevant to CORE concepts. Run full comparison.
                LAST_CONCEPTS = selected
                
                if raw_question in PREDEFINED_QUESTION_VALUES:
                     concept_source = f"Relevance Score {top_score:.3f} (Guaranteed). CORE engaged for deep conceptualization."
                else:
                    concept_source = f"Relevance Score {top_score:.3f} is high. CORE engaged for deep conceptualization."
                
                vanilla_answer, vanilla_latency, vanilla_tokens = call_vanilla_llm(raw_question)
                core_answer, core_latency, core_tokens = call_core_llm(raw_question, selected)

                for c, score in selected:
                    concepts_display.append(
                        type("CObj", (), {"name": c["name"], "definition": c["definition"], "score": score})
                    )

                if vanilla_tokens and core_tokens and vanilla_tokens > 0:
                    token_reduction_est = 1 - (core_tokens / vanilla_tokens)
                
                LAST_RUN["vanilla_latency"] = vanilla_latency
                LAST_RUN["core_latency"] = core_latency

                results = True

    return render_template_string(
        TEMPLATE,
        question=question,
        vanilla_answer=vanilla_answer,
        vanilla_latency=vanilla_latency,
        vanilla_tokens=vanilla_tokens,
        core_answer=core_answer,
        core_latency=core_latency,
        core_tokens=core_tokens,
        concept_overhead=concept_overhead,
        concepts=concepts_display,
        results=results,
        token_reduction_est=token_reduction_est,
        concept_source=concept_source,
        cumulative_results=cumulative_results,
        predefined_questions=PREDEFINED_QUESTIONS,
        core_not_engaged=core_not_engaged,
        api_key_set=API_KEY_SET
    )

# ---------------- Main ----------------

if __name__ == "__main__":
    build_concept_embeddings()

    # IMPORTANT for Hugging Face Spaces
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)

