import streamlit as st
import pandas as pd
import pickle
import os
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from gensim.models.doc2vec import Doc2Vec
from lightgbm import LGBMRegressor
from pymongo import MongoClient
import nltk
from nltk.corpus import words
import re
from PIL import Image, ImageDraw, ImageFont
import textwrap

# ----------------------------
# ✅ STREAMLIT CONFIG (UI Enhancement)
# ----------------------------
st.set_page_config(page_title="Agile Estimator + Story Type", layout="wide", page_icon="📈")

# Inject custom CSS for minimal styling enhancements and a "more beautiful UI"
st.markdown(
    """
    <style>
    /* General App Styling */
    .stApp {
        background-color: #ffffff; /* Clean white background */
        color: #1a1a1a; /* Dark text */
    }
    
    /* Enhance Headers with a modern, slightly vibrant style */
    h1 {
        color: #1e88e5; /* Primary blue for main title */
        font-weight: 800;
        border-bottom: 3px solid #1e88e5;
        padding-bottom: 10px;
        margin-bottom: 25px;
    }
    h2, h3 {
        color: #3f51b5; /* Deeper blue/indigo for subheaders */
        font-weight: 600;
    }
    
    /* Cards/Containers for Results and Data */
    .stContainer {
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); /* Subtle shadow for depth */
        background-color: #f7f9fb; /* Light background for content blocks */
        border: 1px solid #e0e0e0;
    }

    /* Style for buttons and input fields */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 20px;
        transition: all 0.2s ease-in-out;
        background-color: #4caf50; /* Green for main actions */
        color: white;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #388e3c;
    }

    /* Input/Textarea Styling (Predict Both Page) */
    div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea {
        border: 2px solid #bdbdbd; /* Soft border */
        border-radius: 8px;
        padding: 10px;
        background-color: #ffffff;
        box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.05);
        transition: border-color 0.2s;
    }
    div[data-baseweb="input"] input:focus, div[data-baseweb="textarea"] textarea:focus {
        border-color: #1e88e5; /* Highlight on focus */
        box-shadow: 0 0 5px rgba(30, 136, 229, 0.5);
    }
    
    /* Selectbox Styling */
    div[data-baseweb="select"] {
        border: 2px solid #bdbdbd;
        border-radius: 8px;
        background-color: white;
    }

    /* Prediction Result Metrics (Success/Warning) */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        color: #e91e63; /* Pink for emphasis */
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #757575;
    }

    /* Divider */
    .styled-divider {
        margin-top: 15px;
        margin-bottom: 15px;
        border-top: 1px solid #e0e0e0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# 🔒 GLOBAL SEEDING
# ----------------------------
random.seed(42)
np.random.seed(42)

# ----------------------------
# SESSION STATE RERUN FLAG
# ----------------------------
if 'rerun_flag' not in st.session_state:
    st.session_state['rerun_flag'] = False
if 'existing_stories_selected' not in st.session_state:
    st.session_state['existing_stories_selected'] = False


# ----------------------------
# CONFIGURATION
# ----------------------------
PROJECT_ROOT = "/home/rgukt-basar/Pictures/Agile-User-Story-Point-Estimation"
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache_vectors")
os.makedirs(CACHE_DIR, exist_ok=True)

# ----------------------------
# LOAD LGBM / DOC2VEC MODELS
# ----------------------------
@st.cache_resource
def load_lgbm_doc2vec():
    lgbm_path = os.path.join(PROJECT_ROOT, "models", "LGBM_doc2vec_102_NEW.pickle")
    d2v_path = os.path.join(PROJECT_ROOT, "models", "doc2vec_model_100.bin")
    try:
        with open(lgbm_path, 'rb') as f:
            lgbm_model = pickle.load(f)
        d2v_model = Doc2Vec.load(d2v_path)
        return lgbm_model, d2v_model
    except Exception as e:
        # st.exception(e) # Removed exception display for cleaner UI on error
        st.error(f"Model loading failed. Please ensure model files exist at {lgbm_path} and {d2v_path}")
        return None, None

lgbm_model, d2v_model = load_lgbm_doc2vec()

# ----------------------------
# MONGODB FUNCTIONS (REWRITTEN - Total Stories and Project Names)
# ----------------------------
def get_db():
    # Placeholder for actual connection logic
    client = MongoClient("mongodb://localhost:27017/")
    return client["mydb"]

def fetch_user_stories(project_name: str):
    db = get_db()
    return list(db["storypoint"].find(
        {"project": project_name},
        {"_id": 0, "title": 1, "user_story": 1, "point": 1}
    ))

def fetch_total_stories_per_project():
    """Fetches and sums the total stories per project from both 'storypoint' and 'product_backlog' collections."""
    db = get_db()
    
    # Helper to get counts from a specified collection
    def get_counts(collection_name):
        # The aggregation pipeline groups by 'project' field and sums the count.
        # This works because both collections use the 'project' field.
        pipeline = [{"$group": {"_id": "$project", "count": {"$sum": 1}}}]
        return list(db[collection_name].aggregate(pipeline))

    # 1. Get counts from 'storypoint' (old, completed/validated stories)
    counts_sp = {item['_id']: item['count'] for item in get_counts("storypoint")}
    
    # 2. Get counts from 'product_backlog' (new, predicted, and in-progress stories)
    counts_pb = {item['_id']: item['count'] for item in get_counts("product_backlog")}
    
    # 3. Combine counts (summing counts for projects present in both)
    combined_counts = counts_sp.copy()
    for project, count in counts_pb.items():
        combined_counts[project] = combined_counts.get(project, 0) + count
        
    # Format for DataFrame output: [{"Project": name, "Total Stories": count}, ...]
    totals_list = [{"Project": project, "Total Stories": count} for project, count in combined_counts.items()]
    
    # Sort the results by Project name
    return sorted(totals_list, key=lambda x: x['Project'])

# Function to get unique project names for selectbox (UPDATED)
def fetch_unique_project_names():
    db = get_db()
    # Get distinct project names from both relevant collections
    projects_storypoint = db["storypoint"].distinct("project")
    projects_backlog = db["product_backlog"].distinct("project")
    
    all_projects = set(projects_storypoint + projects_backlog)
    
    # Sort and return
    return sorted(list(all_projects))

def fetch_product_backlog():
    db = get_db()
    # Ensure we fetch the flowchart_path field
    return list(db["product_backlog"].find({}, {"_id": 0}).sort("story_point", 1))

def get_story_point_if_exists(project_title: str, story_title: str):
    db = get_db()
    story = db["storypoint"].find_one(
        {"project": project_title, "title": story_title},
        {"_id": 0, "point": 1}
    )
    return story["point"] if story else None

# ----------------------------
# MEANINGFULNESS CHECK
# ----------------------------
try:
    nltk.data.find('corpora/words')
except nltk.downloader.DownloadError:
    nltk.download('words')
finally:
    english_vocab = set(words.words())

def is_meaningful(text: str, threshold: float = 0.3) -> bool:
    tokens = text.lower().split()
    if len(tokens) < 3:
        return False
    valid_count = sum(1 for t in tokens if t in english_vocab)
    return (valid_count / max(len(tokens), 1)) >= threshold

# ----------------------------
# STORY TYPE MODEL TRAINING
# ----------------------------
@st.cache_resource
def train_story_type_model():
    csv_path = os.path.join("data_csv", "data.csv")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        st.error("data_csv/data.csv not found. Cannot train story type model.")
        return None, None, 0.0
    
    df['text'] = df['title'].fillna('') + " " + df['user_story'].fillna('')

    def detect_story_type(text):
        text = text.lower()
        bug_words = ["error", "fail", "bug", "issue", "crash", "fix", "problem", "broken", "defect", "exception"]
        feature_words = ["add", "create", "develop", "implement", "new feature", "build", "introduce", "enable"]
        enhancement_words = ["improve", "update", "optimize", "enhance", "modify", "upgrade", "refactor", "tweak"]

        if any(word in text for word in bug_words):
            return "Bug"
        elif any(word in text for word in enhancement_words):
            return "Enhancement"
        elif any(word in text for word in feature_words):
            return "Feature"
        else:
            return "Feature"

    if 'story_type' not in df.columns:
        df['story_type'] = df['text'].apply(detect_story_type)

    X = df['text']
    y = df['story_type']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test_vec))
    return model, vectorizer, accuracy

story_type_model, story_type_vectorizer, story_type_accuracy = train_story_type_model()

# ----------------------------
# HYBRID STORY TYPE PREDICTION
# ----------------------------
bug_keywords = [
    "fail", "failure", "error", "bug", "crash", "broken", "defect",
    "exception", "unintentionally", "wrong", "incorrect", "truncated",
    "confusing", "flooded", "unwanted", "missing", "incorrectly",
    "mismatch", "not visible"
]

enhancement_keywords = [
    "improve", "update", "optimize", "enhance", "modify",
    "upgrade", "refactor", "tweak", "better", "performance",
    "support", "add", "enable"
]

def contains_keyword(text, keywords):
    text = text.lower()
    for kw in keywords:
        if kw in text:
            return True
    return False

def predict_story_type(title, user_story):
    if story_type_model is None or story_type_vectorizer is None:
        return "Unknown (Model Error)", {"Bug": 0.0, "Feature": 0.0, "Enhancement": 0.0}
    
    text = f"{title} {user_story}".strip()
    if contains_keyword(text, bug_keywords):
        return "Bug", {"Bug": 100.0, "Feature": 0.0, "Enhancement": 0.0}
    if contains_keyword(text, enhancement_keywords):
        return "Enhancement", {"Bug": 0.0, "Feature": 0.0, "Enhancement": 100.0}
    vec = story_type_vectorizer.transform([text])
    probs = story_type_model.predict_proba(vec)[0]
    class_probs = {cls: round(prob*100, 2) for cls, prob in zip(story_type_model.classes_, probs)}
    pred = story_type_model.predict(vec)[0]
    return pred, class_probs

# ----------------------------
# 🌈 FLOWCHART CREATION FUNCTION
# ----------------------------
def create_flowchart_from_story(title, story_text, story_type, output_dir="flow_images"):
    clean_title = re.sub(r'[^\w\-_\. ]', '', title.replace(' ', '_'))[:50]
    os.makedirs(output_dir, exist_ok=True)
    # Use os.path.join(PROJECT_ROOT, output_dir, ...) to ensure a full, absolute path is saved
    output_path = os.path.join(PROJECT_ROOT, output_dir, f"{clean_title}_flow_{story_type}.png")

    raw_steps = [s.strip() for s in re.split(r'[.?!;]', story_text) if s.strip()]

    processed_steps = []
    
    # Start and End steps
    processed_steps.append({"text": "Start", "type": "start"}) 

    for i, step_text in enumerate(raw_steps):
        step_number = i + 1
        status = ""
        action_prefix = "" 
        
        if story_type == "Bug":
            status = "Problem Point" if i == 0 else "Related Issue"
            action_prefix = "Fix" 
        elif story_type == "Feature":
            status = "Core Feature Step" if i == 0 else "Workflow Action"
            action_prefix = "Action" 
        elif story_type == "Enhancement":
            status = "Improvement Area" if i == 0 else "Refinement Task"
            action_prefix = "Improve" 
        else: # Default or unknown
            status = "Detail"
            action_prefix = "Step" 

        # Add number and status/action to the step text for display
        display_text = f"{action_prefix} {step_number}: {step_text.capitalize()}"
        processed_steps.append({"text": display_text, "type": status})

    processed_steps.append({"text": "End", "type": "end"}) 

    # --- Dynamic Sizing for better fit ---
    box_width = 700
    box_height = 90
    margin = 40
    arrow_space = 50

    height = 2 * margin + len(processed_steps) * box_height + (len(processed_steps) - 1) * arrow_space
    width = 900 

    image = Image.new("RGB", (width, height), color="#F4F0FF")
    draw = ImageDraw.Draw(image)

    # Load Font
    try:
        font_path = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf" # Common Linux font path
        if not os.path.exists(font_path):
            font_path = "arial.ttf" # Fallback for Windows or common systems
        font = ImageFont.truetype(font_path, 25)
    except IOError:
        st.warning(f"Could not load custom font '{font_path}'. Using default.")
        font = ImageFont.load_default()
    
    # Colors for different box types
    colors = {
        "start": "#82E0AA",
        "end": "#F5B7B1",  
        "Problem Point": "#EC7063",
        "Related Issue": "#F9E79F",
        "Core Feature Step": "#85C1E9",
        "Workflow Action": "#D7BDE2",
        "Improvement Area": "#5DADE2",
        "Refinement Task": "#A569BD",
        "Detail": "#D6DBDF"
    }

    y_pos = margin
    for i, step_info in enumerate(processed_steps):
        step_text = step_info["text"]
        step_type = step_info["type"]
        
        current_color = colors.get(step_type, colors["Detail"]) 

        x_start = (width - box_width) // 2
        x_end = x_start + box_width

        wrapped_text = textwrap.fill(step_text, width=60) 

        # Draw rounded rectangle
        draw.rounded_rectangle([(x_start, y_pos), (x_end, y_pos + box_height)],
                              radius=30, fill=current_color, outline="black", width=2)

        # Center the text in the box
        bbox = draw.textbbox((0, 0), wrapped_text, font=font, align="center")
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        text_x = x_start + (box_width - text_width) // 2
        text_y = y_pos + (box_height - text_height) // 2
        
        draw.multiline_text((text_x, text_y), wrapped_text, fill="black", font=font, align="center")

        # Draw down arrow between steps
        if i < len(processed_steps) - 1:
            arrow_center_x = width // 2
            arrow_y_start = y_pos + box_height + 15
            arrow_y_end = arrow_y_start + 20
            
            # Draw a simple line arrow
            draw.line([(arrow_center_x, arrow_y_start), (arrow_center_x, arrow_y_end)], fill="black", width=3)
            # Draw arrowhead
            draw.polygon([(arrow_center_x, arrow_y_end),
                          (arrow_center_x - 10, arrow_y_end - 10),
                          (arrow_center_x + 10, arrow_y_end - 10)], fill="black")

        y_pos += box_height + arrow_space

    image.save(output_path)
    return output_path

# ----------------------------
# STREAMLIT APP
# ----------------------------
st.title("Agile Story Point & Story Type Estimator 📈") 

page = st.sidebar.radio("Navigate Pages", [
    "Total Stories", 
    "Existing Stories", 
    "Predict Both", 
    "Product Backlog", 
    "Trash Page",
    "Flowchart" # Added Flowchart page for completion
])

# ----------------------------
# PAGE 1: Total Stories (REVISED)
# ----------------------------
if page == "Total Stories":
    st.header("Total Stories by Project (Combined Count) 📊") 
    
    with st.container():
        # The new function returns a list of dictionaries with keys "Project" and "Total Stories"
        totals = fetch_total_stories_per_project() 
        
        if totals:
            df_totals = pd.DataFrame(totals)
            
            # Calculate and display Grand Total
            total_count = df_totals['Total Stories'].sum()
            st.metric("Grand Total Stories (All Projects)", total_count, help="Includes stories from both 'storypoint' and 'product_backlog' collections.")
            st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
            
            st.markdown("### Count by Project")
            st.dataframe(df_totals, use_container_width=True)
        else:
            st.info("No projects or stories found in the database.")

# ----------------------------
# PAGE 2: Existing Stories (CORRECTED HANGING ISSUE)
# ----------------------------
elif page == "Existing Stories":
    st.header("View Existing Stories by Project 📂") 
    
    project_options = fetch_unique_project_names()
    
    if not project_options:
        st.warning("No projects found in the database.")
        project_title = ""
    else:
        # Selectbox to choose the project
        project_title = st.selectbox(
            "Select Project Title", 
            project_options, 
            index=0 if project_options else None
        )
        
        # New button to explicitly load stories
        if st.button(f"View Stories for '{project_title}'", use_container_width=True, key="view_stories_btn"):
            st.session_state['existing_stories_selected'] = project_title
            # ✅ CORRECTION: Removed st.experimental_rerun() to prevent potential hanging
        
    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
    
    # Conditional display based on button click
    selected_project = st.session_state.get('existing_stories_selected')
    if selected_project and selected_project in project_options: # Added check for validity
        st.subheader(f"Stories in Project: **{selected_project}**")
        
        stories = fetch_user_stories(selected_project)
        if stories:
            for i, s in enumerate(stories, 1):
                # Use st.container for a visual card effect
                with st.container():
                    st.markdown(f"### {i}. {s['title']}")
                    st.success(f"**Estimated Point:** {s['point']}")
                    with st.expander("View Full User Story"):
                        st.write(s['user_story'])
                st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
        else:
            st.warning(f"No stories found in the 'storypoint' collection for project '**{selected_project}**'.")
            # Keep st.session_state['existing_stories_selected'] set so the subheader remains, but warn the user.
    elif project_options:
        st.info("Select a project from the dropdown and click **'View Stories'** to display them here.")
        
# ----------------------------
# PAGE 3: Predict Both 
# ----------------------------
elif page == "Predict Both":
    st.header("Predict Story Type & Story Point for New Story 🔮") 

    # Initialize 'predicted' state if it doesn't exist outside the form
    if 'predicted' not in st.session_state:
        st.session_state['predicted'] = {}

    with st.form("prediction_form"):
        # --- Project Selection/Creation Logic ---
        project_options = fetch_unique_project_names()
        project_options.insert(0, "Create New Project")
        
        selected_project_option = st.selectbox(
            "Select Existing Project or Create New", 
            project_options,
            index=0,
            key="project_selector"
        )
        
        project_input = ""
        if selected_project_option == "Create New Project":
            project_input = st.text_input("Enter New Project Title", key="new_project_title")
        else:
            project_input = selected_project_option
        # ---------------------------------------
        
        title_input = st.text_input("Story Title (e.g., Implement dark mode)", help="Enter a concise title for the story.")
        story_input = st.text_area("Story Description (As a <user>, I want <goal>, so that <reason>)", 
                                     help="Enter the full user story or detailed description.")
        
        st.markdown(f"**Model Performance:** Story Type Accuracy: **{story_type_accuracy:.2f}**")

        predict_button = st.form_submit_button("✨ Predict Story Point & Type", type="primary")
        

    if predict_button:
        if not project_input or not title_input or not story_input:
            st.error("🛑 Please ensure the Project Title, Story Title, and Story Description are all filled out!")
        elif project_input == "Create New Project":
            st.error("🛑 Please enter a title for the new project!")
        elif not is_meaningful(story_input):
            st.error("⚠️ Story description is not meaningful. Please provide more detail for accurate prediction.")
        elif d2v_model is None or lgbm_model is None:
              st.error("❌ Cannot predict points. Models failed to load. Please check file paths.")
        else:
            with st.spinner("Processing story and generating predictions..."):
                # Predict Type
                story_type, story_type_probs = predict_story_type(title_input, story_input)
                existing_point = get_story_point_if_exists(project_input, title_input)
                
                # Predict Point 
                if existing_point is not None:
                    story_point = existing_point
                else:
                    try:
                        text_vec = d2v_model.infer_vector(
                            (title_input + " " + story_input).lower().split(),
                            alpha=0.025, min_alpha=0.025, epochs=40
                        )

                        expected_features = lgbm_model.n_features_in_
                        actual_features = len(text_vec)

                        if actual_features != expected_features:
                            if actual_features < expected_features:
                                text_vec = np.pad(text_vec, (0, expected_features - actual_features), mode='constant')
                            else:
                                text_vec = text_vec[:expected_features]

                        X = pd.DataFrame([text_vec])
                        pred_value = lgbm_model.predict(X)[0]
                        story_point = int(np.clip(np.round(pred_value), 1, 13))

                    except Exception as e:
                        st.error(f"Story Point Prediction failed: {e}")
                        story_point = "Error"

                # Generate Flowchart and get the local path
                flowchart_path = create_flowchart_from_story(title_input, story_input, story_type)

                st.session_state['predicted'] = {
                    "project": project_input,
                    "title": title_input,
                    "user_story": story_input,
                    "story_type": story_type,
                    "story_type_probs": story_type_probs,
                    "story_point": story_point,
                    "flowchart_path": flowchart_path 
                }

    if st.session_state.get('predicted'):
        pred = st.session_state['predicted']
        
        st.subheader("✅ Prediction Results")
        
        with st.container():
            col1, col2 = st.columns(2)
            col1.metric("Predicted Story Type", f"**{pred['story_type']}**", delta=f"Acc: {story_type_accuracy:.2f}")
            col2.metric("Predicted Story Point", f"**{pred['story_point']}**", delta="Fibonacci Scale")
        
            st.markdown(f"**Type Probabilities:** {pred['story_type_probs']}")
        
        st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
        
        # Display Flowchart in an expander
        if 'flowchart_path' in pred and os.path.exists(pred['flowchart_path']):
            with st.expander(f"🖼️ View Generated Flowchart for: {pred['title']}", expanded=False):
                st.image(pred['flowchart_path'], caption=f"Generated Flowchart: {pred['story_type']}")

        # Push to Backlog Button
        if st.button("🚀 Push to Product Backlog", use_container_width=True, type="primary"): 
            db = get_db()
            db["product_backlog"].insert_one({
                "project": pred['project'],
                "title": pred['title'],
                "user_story": pred['user_story'],
                "story_type": pred['story_type'],
                "story_type_probs": pred['story_type_probs'],
                "story_point": pred['story_point'],
                "flowchart_path": pred['flowchart_path'],
                "priority": 5,
                "status": "Assigned"
            })
            st.success("Story successfully pushed to Product Backlog! 🎉")
            st.session_state['predicted'] = {}
            st.experimental_rerun()

# ----------------------------
# PAGE 4: Product Backlog
# ----------------------------
elif page == "Product Backlog":
    st.header("Product Backlog (Sorted by Story Point) 📋") 
    db = get_db()
    backlog_items = fetch_product_backlog()
    
    if 'show_flowcharts' not in st.session_state:
        st.session_state['show_flowcharts'] = {}

    if backlog_items:
        for item in backlog_items:
            title = item.get("title", "Untitled")
            project = item.get("project", "Unknown")
            story_desc = item.get("user_story", "")
            point = item.get("story_point", 0)
            story_type = item.get("story_type", "Feature")
            status = item.get("status", "Assigned")
            flowchart_path = item.get("flowchart_path")

            with st.container():
                st.subheader(f"**{title}** - *{project}*")
                
                col_type, col_point, col_status = st.columns(3)
                col_type.metric("Type", story_type)
                col_point.metric("Points", point)
                col_status.metric("Status", status)
                
                st.markdown("---") 
                
                with st.expander("View Description"):
                    st.write(story_desc)

                # Flowchart toggle
                if flowchart_path and os.path.exists(flowchart_path):
                    if title not in st.session_state['show_flowcharts']:
                        st.session_state['show_flowcharts'][title] = False
                    
                    toggle_key = f"toggle_flow_{title}"
                    
                    if st.button("🖼️ View Flowchart", key=toggle_key): 
                        st.session_state['show_flowcharts'][title] = not st.session_state['show_flowcharts'][title]
                        st.experimental_rerun() 
                    
                    if st.session_state['show_flowcharts'][title]:
                        st.image(flowchart_path, caption=f"Flowchart: {title}")


                # Status and Delete controls at the bottom
                st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)
                col_status_control, col_delete = st.columns([3, 1])
                
                with col_status_control:
                    new_status = st.selectbox(f"Change Status for '{title}'",
                                             ["Assigned", "In Progress", "Completed"],
                                             index=["Assigned", "In Progress", "Completed"].index(status),
                                             key=title + "_status")
                with col_delete:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button(f"🗑️ Move to Trash", key=title + "_delete", use_container_width=True): 
                        if status == "Completed":
                            db["completed_deleted"].insert_one(item)
                            db["product_backlog"].delete_one({"title": title})
                            st.success(f"'{title}' moved to Finished & Deleted in Trash.")
                        else:
                            db["trash_deleted"].insert_one(item)
                            db["product_backlog"].delete_one({"title": title})
                            st.warning(f"'{title}' moved to Not Finished & Deleted in Trash.")
                        st.experimental_rerun()
                
                if new_status != status:
                    db["product_backlog"].update_one({"title": title}, {"$set": {"status": new_status}})
                    st.success(f"Status updated to {new_status}!")
                    st.experimental_rerun()
    else:
        st.info("The Product Backlog is empty. Use the 'Predict Both' page to add new stories.")

# ----------------------------
# PAGE 5: Trash Page
# ----------------------------
elif page == "Trash Page":
    st.header("Trash Management 🚮") 
    db = get_db()
    tab1, tab2 = st.tabs(["Finished & Deleted", "Not Finished & Deleted"])

    with tab1:
        st.markdown("### Finished & Deleted (Completed before deletion)")
        completed = list(db["completed_deleted"].find({}, {"_id": 0})) 
        if completed:
            for item in completed:
                title = item['title']
                
                with st.container():
                    st.subheader(f"**{title}** - *{item['project']}*")
                    st.markdown(f"**Status at Deletion:** Completed")
                    
                    col_recover, col_delete_perm = st.columns(2)
                    
                    with col_recover:
                        if st.button(f"↩️ Recover '{title}'", key=title + "_recover_done", use_container_width=True): 
                            db["product_backlog"].insert_one(item)
                            db["completed_deleted"].delete_one({"title": title})
                            st.success(f"Recovered '{title}' to Product Backlog.")
                            st.experimental_rerun()
                    
                    with col_delete_perm:
                        if st.button(f"❌ Delete Permanently", key=title + "_delete_perm_done", use_container_width=True): 
                            db["completed_deleted"].delete_one({"title": title})
                            st.error(f"Permanently deleted '{title}'.")
                            st.experimental_rerun()
                    st.markdown("---") 
        else:
            st.info("No finished & deleted stories found.")
        

    with tab2:
        st.markdown("### Not Finished & Deleted (Deleted while assigned/in progress)")
        trash = list(db["trash_deleted"].find({}, {"_id": 0}))
        if trash:
            for item in trash:
                title = item['title']
                
                with st.container():
                    st.subheader(f"**{title}** - *{item['project']}*")
                    st.markdown(f"**Status at Deletion:** {item.get('status', 'Unknown')}")
                    
                    col_recover, col_delete_perm = st.columns(2)

                    with col_recover:
                        if st.button(f"↩️ Recover '{title}'", key=title + "_recover_notdone", use_container_width=True): 
                            db["product_backlog"].insert_one(item)
                            db["trash_deleted"].delete_one({"title": title})
                            st.success(f"Recovered '{title}' to Product Backlog.")
                            st.experimental_rerun()
                    
                    with col_delete_perm:
                        if st.button(f"❌ Delete Permanently", key=title + "_delete_perm_notdone", use_container_width=True): 
                            db["trash_deleted"].delete_one({"title": title})
                            st.error(f"Permanently deleted '{title}'.")
                            st.experimental_rerun()
                    st.markdown("---")
        else:
            st.info("No not finished & deleted stories found.")

# ----------------------------
# PAGE 6: Flowchart (The new page)
# ----------------------------
elif page == "Flowchart":
    st.header("🧭 Flowchart Generator — Demo")
    
    demo_story_title = "User Registration and Verification Process"
    demo_story_text = (
        "As a new user, I must provide my email and a secure password to register. "
        "The system validates the input format and checks for existing accounts. "
        "A verification email is sent to the provided address with a unique link. "
        "The user clicks the link, which confirms their email. "
        "Finally, the account status is updated from 'pending' to 'active'."
    )
    demo_story_type = "Feature" # Assuming Feature for this demo

    st.markdown("This page demonstrates the dynamic Flowchart generation capability using a fixed example story. **Note: The real-time generation happens automatically on the 'Predict Both' page.**")
    st.text_area("Demo Story Text", value=demo_story_text, height=150, disabled=True)

    if st.button("🪄 Generate Flowchart Demo"):
        path = create_flowchart_from_story(demo_story_title, demo_story_text, demo_story_type)
        st.image(path, caption=f"📘 Registration Flowchart Demo - Type: {demo_story_type}")
        st.success("✅ Flowchart Generated Successfully!")
