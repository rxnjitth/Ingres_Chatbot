import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from ml_predictor import GroundwaterPredictor
import ollama
from difflib import SequenceMatcher
from deep_translator import GoogleTranslator

import os

# Check if running in Streamlit context
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is not None:
        # Page configuration
        st.set_page_config(
            page_title="INGRES Virtual Assistant",
            page_icon="🌊",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # Custom CSS
        st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        background-color: #1e1e1e;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        color: #e0e0e0;
    }
    .stChatMessage [data-testid="stMarkdownContainer"] {
        color: #e0e0e0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] h3 {
        color: #00d4ff;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .stMetric {
        background: rgba(255, 255, 255, 0.05);
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 3px solid #00d4ff;
    }
    [data-testid="stSidebar"] .stMetric label {
        color: #b0b0b0 !important;
        font-size: 0.9rem;
    }
    [data-testid="stSidebar"] .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.8rem;
        font-weight: bold;
    }
    [data-testid="stSidebar"] .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.1);
    }
    [data-testid="stSidebar"] ul {
        color: #c0c0c0;
    }
    [data-testid="stSidebar"] li {
        margin-bottom: 0.5rem;
    }
    .sidebar-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .sidebar-header h2 {
        color: white;
        margin: 0;
        font-size: 1.3rem;
    }
</style>
""", unsafe_allow_html=True)
except (ImportError, AttributeError):
    pass

# Load data
@st.cache_data
def load_ingres_data():
    """Load the INGRES groundwater data"""
    df = pd.read_csv('cleaned_data/ingres_tamilnadu_2025.csv')
    return df

@st.cache_resource
def load_ml_predictor():
    """Load the ML prediction model"""
    predictor = GroundwaterPredictor()
    
    # Load historical data first (needed for predictions)
    predictor.load_historical_data()
    
    # Try to load pre-trained models
    if not predictor.load_models():
        # If models don't exist, train them
        predictor.train_district_models()
        predictor.save_models()
    
    return predictor

# Initialize Anthropic client
def get_anthropic_client():
    """Initialize Anthropic API client"""
    # For demo purposes, we'll simulate responses
    # In production, use: return Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return None

# Initialize translator
@st.cache_resource
def get_translator():
    """Initialize Google Translator"""
    return GoogleTranslator(source='auto', target='en')

def translate_text(text, target_lang='en', translator=None):
    """Translate text to target language"""
    if target_lang == 'en' or not text:
        return text
    
    try:
        # Create translator for target language
        translator = GoogleTranslator(source='auto', target=target_lang)
        
        # Split text into chunks to handle large texts (deep_translator has 5000 char limit)
        chunks = text.split('\n\n')
        translated_chunks = []
        
        for chunk in chunks:
            if chunk.strip() and len(chunk) > 0:
                # Further split if chunk is too large
                if len(chunk) > 4500:
                    sentences = chunk.split('. ')
                    translated_sentences = []
                    for sentence in sentences:
                        if sentence.strip():
                            translated_sentences.append(translator.translate(sentence))
                    translated_chunks.append('. '.join(translated_sentences))
                else:
                    translated_chunks.append(translator.translate(chunk))
            else:
                translated_chunks.append(chunk)
        
        return '\n\n'.join(translated_chunks)
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def detect_language(text):
    """Detect language of input text"""
    try:
        from deep_translator import single_detection
        detected = single_detection(text, api_key=None)
        return detected
    except:
        return 'en'

def generate_llm_response(user_query, data_context, model="llama3.2:1b", language='en'):
    """Generate natural language response using Ollama LLM"""
    try:
        # Language-specific instructions
        lang_instruction = ""
        if language == 'ta':
            lang_instruction = "\nIMPORTANT: Respond in Tamil language (தமிழ்). Use Tamil script for your entire response."
        elif language == 'hi':
            lang_instruction = "\nIMPORTANT: Respond in Hindi language (हिंदी). Use Devanagari script for your entire response."
        
        # Create a detailed prompt with the data context
        prompt = f"""You are INGRES Virtual Assistant, a friendly and knowledgeable expert on groundwater data for Tamil Nadu, India.{lang_instruction} 

User Question: {user_query}

Data Context:
{data_context}

Instructions:
- Be conversational and natural - respond like a helpful assistant
- For greetings (hi, hello, how are you): Respond warmly and ask how you can help
- For casual questions: Give friendly, brief answers without overwhelming with data
- For data-specific questions: Provide clear, detailed answers with metrics
- Use bullet points ONLY when presenting actual data/statistics
- Include relevant metrics with units (MCM for volume, % for percentages) when discussing groundwater
- Add status indicators (✅ Safe, ⚡ Semi-Critical, ⚠️ Critical, 🚨 Over-Exploited) only for groundwater status
- If data shows concerning trends, add warnings or recommendations
- Format numbers with commas for readability
- Don't force groundwater data into every response - answer what the user actually asks

Response:"""

        # Call Ollama
        response = ollama.chat(
            model=model,
            messages=[{
                'role': 'user',
                'content': prompt
            }],
            options={
                'temperature': 0.3,  # Lower temperature for more focused responses
                'top_p': 0.9,
                'num_predict': 300,  # Cap response length for faster generation
                'num_ctx': 2048,  # Smaller context window = faster processing
            }
        )
        
        return response['message']['content']
    
    except Exception as e:
        # Fallback to template-based response if Ollama fails
        print(f"Ollama error: {e}")
        return None

def query_database(user_query, df, predictor=None):
    """Extract relevant data based on user query with intelligent understanding"""
    user_query_lower = user_query.lower().strip()
    
    # Fuzzy matching helper function
    def fuzzy_match(word, word_list, threshold=0.7):
        """Check if word fuzzy matches any word in word_list"""
        for item in word_list:
            if SequenceMatcher(None, word, item).ratio() >= threshold:
                return True
        return False
    
    # Handle greetings and casual queries first
    greetings = ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening', 'helo', 'hii', 'hiii']
    casual_queries = ['how are you', 'what can you do', 'help', 'who are you', 'what is your name', 'thank', 'thanks', 'bye', 'goodbye']
    
    # Check for greetings with fuzzy matching
    words = user_query_lower.split()
    if len(user_query_lower) < 30:
        for word in words:
            if any(greeting in word for greeting in greetings) or fuzzy_match(word, greetings, 0.8):
                return {'type': 'greeting'}
    
    # Check for casual/help queries
    if any(casual in user_query_lower for casual in casual_queries):
        return {'type': 'casual'}
    
    # Extract district name first (will be useful for all queries)
    districts = df['District_Name'].tolist()
    found_district = None
    
    # Common abbreviations and aliases for Tamil Nadu districts
    district_aliases = {
        'cbe': 'COIMBATORE', 'kovai': 'COIMBATORE', 'coimbatore': 'COIMBATORE',
        'chennai': 'CHENNAI', 'mds': 'CHENNAI', 'madras': 'CHENNAI',
        'mdu': 'MADURAI', 'madurai': 'MADURAI',
        'trichy': 'TIRUCHIRAPPALLI', 'tiruchi': 'TIRUCHIRAPPALLI', 'trich': 'TIRUCHIRAPPALLI',
        'salem': 'SALEM', 'slm': 'SALEM',
        'erode': 'ERODE', 'erd': 'ERODE',
        'tiruppur': 'TIRUPPUR', 'tpr': 'TIRUPPUR', 'tirupur': 'TIRUPPUR',
        'vellore': 'VELLORE', 'vlr': 'VELLORE',
        'thanjavur': 'THANJAVUR', 'tanjore': 'THANJAVUR', 'tnj': 'THANJAVUR',
        'dindigul': 'DINDIGUL', 'dgl': 'DINDIGUL',
        'theni': 'THENI',
        'karur': 'KARUR', 'krr': 'KARUR',
        'ariyalur': 'ARIYALUR',
        'cuddalore': 'CUDDALORE', 'cdlr': 'CUDDALORE',
        'dharmapuri': 'DHARMAPURI', 'dpi': 'DHARMAPURI',
        'krishnagiri': 'KRISHNAGIRI', 'kgi': 'KRISHNAGIRI',
        'namakkal': 'NAMAKKAL', 'nmk': 'NAMAKKAL',
        'perambalur': 'PERAMBALUR', 'pmb': 'PERAMBALUR',
        'pudukkottai': 'PUDUKKOTTAI', 'pdk': 'PUDUKKOTTAI',
        'ramanathapuram': 'RAMANATHAPURAM', 'rmd': 'RAMANATHAPURAM', 'ramnad': 'RAMANATHAPURAM',
        'sivagangai': 'SIVAGANGAI', 'sivaganga': 'SIVAGANGAI',
        'tenkasi': 'TENKASI',
        'tirunelveli': 'TIRUNELVELI', 'tvl': 'TIRUNELVELI', 'nellai': 'TIRUNELVELI',
        'thoothukudi': 'THOOTHUKUDI', 'tuticorin': 'THOOTHUKUDI', 'tuti': 'THOOTHUKUDI',
        'tiruvallur': 'TIRUVALLUR', 'tlr': 'TIRUVALLUR',
        'tiruvannamalai': 'TIRUVANNAMALAI', 'tvm': 'TIRUVANNAMALAI',
        'villupuram': 'VILLUPURAM', 'vlpm': 'VILLUPURAM',
        'virudhunagar': 'VIRUDHUNAGAR', 'vnr': 'VIRUDHUNAGAR',
        'kancheepuram': 'KANCHEEPURAM', 'kanchi': 'KANCHEEPURAM',
        'chengalpattu': 'CHENGALPATTU', 'cgpt': 'CHENGALPATTU',
        'kallakurichi': 'KALLAKURICHCHI', 'kallakurichchi': 'KALLAKURICHCHI',
        'mayiladuthurai': 'MAYILADUTHURAI', 'mayuram': 'MAYILADUTHURAI',
        'nagapattinam': 'NAGAPATTINAM', 'ngp': 'NAGAPATTINAM',
        'thiruvarur': 'THIRUVARUR', 'tvr': 'THIRUVARUR',
        'ranipet': 'RANIPET',
        'tirupathur': 'TIRUPATHUR',
        'nilgiris': 'THE NILGIRIS', 'ooty': 'THE NILGIRIS', 'nilgiri': 'THE NILGIRIS',
        'kanyakumari': 'KANNIYAKUMARI', 'kanniyakumari': 'KANNIYAKUMARI', 'kk': 'KANNIYAKUMARI',
    }
    
    # Check abbreviations/aliases first
    for word in user_query_lower.split():
        word_clean = word.strip('?,.')
        if word_clean in district_aliases:
            found_district = district_aliases[word_clean]
            break
    
    # Collect all potential matches with their match quality scores
    potential_matches = []
    words = user_query_lower.split()
    query_clean = user_query_lower.replace(' ', '')
    
    for district in districts:
        district_lower = district.lower().strip()
        district_clean = district_lower.replace(' ', '')
        
        matched = False
        
        # Strategy 1: Exact full match (highest priority - score 100)
        if district_lower == user_query_lower:
            potential_matches.append((district, 100, len(district_lower)))
            continue
        
        # Strategy 2: Exact match as complete word in query (score 95)
        if district_lower in words:
            potential_matches.append((district, 95, len(district_lower)))
            continue
        
        # Strategy 3: Space-agnostic exact match (score 90)
        if district_clean == query_clean:
            potential_matches.append((district, 90, len(district_clean)))
            continue
        
        # Strategy 4: District name appears as complete word with boundaries (score 85)
        if f' {district_lower} ' in f' {user_query_lower} ':
            potential_matches.append((district, 85, len(district_lower)))
            continue
        
        # Strategy 5: Single query word exactly matches district (space-agnostic) (score 80)
        for word in words:
            word_clean = word.replace(' ', '')
            if len(word_clean) >= 5 and word_clean == district_clean:
                potential_matches.append((district, 80, len(word_clean)))
                matched = True
                break
        
        if matched:
            continue
        
        # Strategy 6: Query starts with district name (score 70-75)
        if len(query_clean) >= 5 and query_clean.startswith(district_clean):
            # Longer district names get higher scores
            score = 70 + min(len(district_clean) / len(query_clean) * 5, 5)
            potential_matches.append((district, score, len(district_clean)))
            continue
        
        # Strategy 7: District starts with query (score 65-70)
        if len(query_clean) >= 5 and district_clean.startswith(query_clean):
            # Longer query matches get higher scores
            score = 65 + min(len(query_clean) / len(district_clean) * 5, 5)
            potential_matches.append((district, score, len(query_clean)))
            continue
        
        # Strategy 8: Substring match with significant length (score 50-60)
        # Only if the match is substantial relative to both strings
        if len(district_clean) >= 6 and district_clean in query_clean:
            match_ratio = len(district_clean) / len(query_clean)
            if match_ratio >= 0.5:  # District is at least 50% of query
                score = 50 + min(match_ratio * 10, 10)
                potential_matches.append((district, score, len(district_clean)))
                continue
        
        # Strategy 9: Query word substantially matches district (score 40-50)
        for word in words:
            word_clean = word.replace(' ', '')
            if len(word_clean) >= 5 and word_clean in district_clean:
                match_ratio = len(word_clean) / len(district_clean)
                if match_ratio >= 0.6:  # Word is at least 60% of district name
                    score = 40 + min(match_ratio * 10, 10)
                    potential_matches.append((district, score, len(word_clean)))
                    matched = True
                    break
        
        if matched:
            continue
    
    # Select the best match: highest score first, then longest match
    if potential_matches:
        potential_matches.sort(key=lambda x: (x[1], x[2]), reverse=True)
        found_district = potential_matches[0][0]
    
    # Check for prediction queries - expanded keywords with fuzzy matching
    prediction_keywords = [
        'predict', 'future', 'forecast', 'projection', 'next year',
        '2026', '2027', '2028', '2029', '2030',
        'will be', 'what will', 'how will', 'in the future',
        'predikshun', 'forcast', 'futur'  # Common typos
    ]
    
    is_prediction = any(word in user_query_lower for word in prediction_keywords)
    
    # Fuzzy matching for prediction keywords
    if not is_prediction:
        for word in words:
            if len(word) >= 4:  # Only check words with 4+ chars
                if fuzzy_match(word, ['predict', 'future', 'forecast'], 0.75):
                    is_prediction = True
                    break
    
    # Also check if asking about future level/status with year
    if not is_prediction:
        for year in ['2026', '2027', '2028', '2029', '2030']:
            if year in user_query_lower and any(word in user_query_lower for word in ['level', 'status', 'what', 'how', 'is', 'be']):
                is_prediction = True
                break
    
    # Handle prediction queries
    if is_prediction:
        result = {}
        if found_district and predictor:
            result['type'] = 'prediction'
            result['district'] = found_district.upper()
            result['predictions'] = predictor.predict_future(found_district.upper(), years_ahead=5)
            result['historical'] = predictor.get_historical_trends(found_district.upper())
        elif predictor:
            result['type'] = 'state_prediction'
            result['predictions'] = predictor.predict_state_summary(years_ahead=5)
        else:
            result['type'] = 'general'
        return result
    
    # Handle current status queries for specific district
    if found_district:
        district_data = df[df['District_Name'].str.lower() == found_district.lower()].iloc[0]
        result = {
            'type': 'district_specific',
            'district': district_data['District_Name'],
            'data': district_data.to_dict()
        }
        return result
    
    # Handle category-based queries
    if any(word in user_query_lower for word in ['critical', 'over-exploited', 'overexploited', 'over exploited']):
        result = {'type': 'category_filter'}
        if any(word in user_query_lower for word in ['over-exploited', 'overexploited', 'over exploited']):
            result['data'] = df[df['Category'] == 'Over-Exploited']
            result['category'] = 'Over-Exploited'
        else:
            result['data'] = df[df['Category'].isin(['Critical', 'Over-Exploited'])]
            result['category'] = 'Critical'
        return result
    
    if 'safe' in user_query_lower and not any(word in user_query_lower for word in ['unsafe', 'not safe']):
        result = {
            'type': 'category_filter',
            'data': df[df['Category'] == 'Safe'],
            'category': 'Safe'
        }
        return result
    
    # Handle summary/statistics queries
    if any(word in user_query_lower for word in ['total', 'summary', 'statistics', 'overall', 'state', 'tamil nadu', 'tamilnadu', 'all districts']):
        result = {
            'type': 'summary',
            'data': {
                'total_recharge': df['Total_Annual_Recharge'].sum(),
                'total_extraction': df['Total_Extraction'].sum(),
                'avg_stage': df['Stage_Of_Extraction_Percent'].mean(),
                'safe_count': len(df[df['Category'] == 'Safe']),
                'semi_critical_count': len(df[df['Category'] == 'Semi-Critical']),
                'critical_count': len(df[df['Category'] == 'Critical']),
                'over_exploited_count': len(df[df['Category'] == 'Over-Exploited']),
                'total_districts': len(df)
            }
        }
        return result
    
    # Handle comparison queries
    if any(word in user_query_lower for word in ['compare', 'comparison', 'versus', 'vs', 'difference between']):
        result = {
            'type': 'comparison',
            'data': df[['District_Name', 'Total_Annual_Recharge', 'Total_Extraction', 
                       'Stage_Of_Extraction_Percent', 'Category']]
        }
        return result
    
    # Handle list/show queries
    if any(word in user_query_lower for word in ['list', 'show all', 'which districts', 'what are']):
        if any(word in user_query_lower for word in ['critical', 'over-exploited']):
            result = {'type': 'category_filter'}
            if 'over-exploited' in user_query_lower:
                result['data'] = df[df['Category'] == 'Over-Exploited']
                result['category'] = 'Over-Exploited'
            else:
                result['data'] = df[df['Category'].isin(['Critical', 'Over-Exploited'])]
                result['category'] = 'Critical'
            return result
        elif 'safe' in user_query_lower:
            result = {
                'type': 'category_filter',
                'data': df[df['Category'] == 'Safe'],
                'category': 'Safe'
            }
            return result
    
    # Default: provide helpful information
    result = {
        'type': 'general',
        'data': df
    }
    
    return result

def generate_response(user_query, db_result, df, predictor=None, language='en', translator=None):
    """Generate natural language response based on database results"""
    
    # Try to use LLM for more natural responses
    use_llm = True  # Set to False to use template-based responses
    
    # Handle greetings
    if db_result.get('type') == 'greeting':
        if use_llm:
            data_context = """You are a friendly groundwater data assistant for Tamil Nadu.
The user is greeting you.
Respond warmly and briefly introduce yourself as INGRES Virtual Assistant.
Ask how you can help them with groundwater data today.
Keep it short and natural - 2-3 sentences max."""
            
            llm_response = generate_llm_response(user_query, data_context, language=language)
            if llm_response:
                return llm_response
        
        # Fallback greeting
        greeting_text = """Hello! 👋 I'm INGRES Virtual Assistant, here to help you with groundwater data for Tamil Nadu. How can I assist you today?"""
        if language != 'en':
            greeting_text = translate_text(greeting_text, language, translator)
        return greeting_text
    
    # Handle casual queries
    if db_result.get('type') == 'casual':
        if use_llm:
            data_context = f"""You are INGRES Virtual Assistant.
The user asked: {user_query}

You can help with:
- Groundwater status for 38 districts in Tamil Nadu (2025 data)
- Future predictions (2026-2030) using ML models
- Critical/over-exploited district information
- State-level statistics and trends

Respond naturally to their query. If they're asking what you can do, briefly explain your capabilities.
If they're thanking you, respond graciously.
Keep it conversational and helpful."""
            
            llm_response = generate_llm_response(user_query, data_context, language=language)
            if llm_response:
                return llm_response
        
        casual_text = """I'm INGRES Virtual Assistant! I can help you with:

• Current groundwater status for any Tamil Nadu district
• Future predictions (2026-2030) using ML models
• Critical and over-exploited areas
• State-wide statistics and trends

What would you like to know?"""
        if language != 'en':
            casual_text = translate_text(casual_text, language, translator)
        return casual_text
    
    if db_result.get('type') == 'prediction':
        if 'district' in db_result and db_result.get('predictions') is not None:
            district = db_result['district']
            predictions = db_result['predictions']
            historical = db_result.get('historical')
            
            # Check if user asked for a specific year
            user_query_lower = user_query.lower()
            specific_year = None
            for year in [2026, 2027, 2028, 2029, 2030]:
                if str(year) in user_query_lower:
                    specific_year = year
                    break
            
            # Use LLM for prediction responses
            if use_llm:
                # Build comprehensive prediction context
                pred_data = []
                for _, row in predictions.iterrows():
                    year_data = f"Year {int(row['Year'])}:"
                    for col in row.index:
                        if col not in ['Year', 'District'] and not pd.isna(row[col]):
                            if 'Recharge' in col:
                                year_data += f"\n  - Annual Recharge: {row[col]:,.2f} MCM"
                            elif 'Extractable' in col:
                                year_data += f"\n  - Extractable Resource: {row[col]:,.2f} MCM"
                            elif col == 'Total':
                                year_data += f"\n  - Total Extraction: {row[col]:,.2f} MCM"
                            elif 'Extraction(%)' in col:
                                year_data += f"\n  - Extraction Stage: {row[col]:.2f}%"
                                # Add category
                                ext_pct = row[col]
                                if ext_pct >= 100:
                                    year_data += " (🚨 Over-Exploited - CRITICAL ALERT)"
                                elif ext_pct >= 90:
                                    year_data += " (⚠️ Critical - High Risk)"
                                elif ext_pct >= 70:
                                    year_data += " (⚡ Semi-Critical - Caution)"
                                else:
                                    year_data += " (✅ Safe)"
                    pred_data.append(year_data)
                
                predictions_text = "\n\n".join(pred_data)
                
                # Build historical context
                historical_text = ""
                if historical is not None and len(historical) > 0:
                    hist_data = []
                    for _, row in historical.iterrows():
                        hist_data.append(f"  - {int(row['Year'])}: {row.get('Stage of Ground Water Extraction(%)', 'N/A')}% extraction")
                    historical_text = f"\n\nHistorical Trends (2021-2025):\n" + "\n".join(hist_data)
                
                # Get model accuracy
                accuracy_text = ""
                avg_accuracy = None
                if district in predictor.model_accuracies:
                    avg_accuracy = predictor.get_model_accuracy(district)
                    if avg_accuracy and avg_accuracy > 0:
                        accuracy_text = f"\n\nML Model Performance:\n  - Average Accuracy: {avg_accuracy:.1f}%\n  - Model Types: Random Forest, Gradient Boosting, Polynomial Regression (degree 2)\n  - Training Data: 2021-2025 historical records\n  - Cross-validation: 5-fold CV"
                
                # Build accuracy note
                accuracy_note = ""
                if avg_accuracy and avg_accuracy > 0:
                    accuracy_note = f" The models achieved {avg_accuracy:.1f}% accuracy on training data."
                
                data_context = f"""District: {district}
Prediction Request: {user_query}
Specific Year: {specific_year if specific_year else "All years (2026-2030)"}

FUTURE PREDICTIONS (2026-2030):
{predictions_text}{historical_text}{accuracy_text}

Category Classification:
- Safe: <70% extraction (sustainable levels)
- Semi-Critical: 70-90% extraction (needs monitoring)
- Critical: 90-100% extraction (high risk)
- Over-Exploited: >100% extraction (UNSUSTAINABLE - immediate action needed)

Note: These are ML-powered predictions based on 5 years of historical data.{accuracy_note}"""

                llm_response = generate_llm_response(user_query, data_context)
                if llm_response:
                    return llm_response
            
            # Fallback to template if LLM fails (should rarely happen)
            # Filter predictions if specific year requested
            if specific_year:
                predictions = predictions[predictions['Year'] == specific_year]
                response = f"""**🔮 {district} District Groundwater Prediction for {specific_year}**

Based on historical trends analysis:

"""
            else:
                response = f"""**🔮 Future Predictions for {district} District (2026-2030)**

Based on historical trends from past years, here are the projected groundwater metrics:

"""
            
            for _, row in predictions.iterrows():
                year = int(row['Year'])
                if not specific_year:
                    response += f"\n**Year {year}:**\n"
                
                # Check actual column names in predictions
                extraction_pct = None
                for col in row.index:
                    if col not in ['Year', 'District']:
                        if 'Recharge' in col:
                            response += f"• Annual Recharge: **{row[col]:,.2f} MCM**\n"
                        elif 'Extractable' in col:
                            response += f"• Extractable Resource: **{row[col]:,.2f} MCM**\n"
                        elif col == 'Total':
                            response += f"• Total Extraction: **{row[col]:,.2f} MCM**\n"
                        elif 'Extraction(%)' in col:
                            extraction_pct = row[col]
                            response += f"• Extraction Stage: **{extraction_pct:.2f}%**\n"
                
                # Add category prediction
                if extraction_pct is not None:
                    if extraction_pct >= 100:
                        response += f"• Predicted Category: 🚨 **Over-Exploited**\n"
                        if specific_year:
                            response += f"\n⚠️ **Alert:** {district} is predicted to remain Over-Exploited with {extraction_pct:.1f}% extraction rate - exceeding sustainable levels.\n"
                    elif extraction_pct >= 90:
                        response += f"• Predicted Category: ⚠️ **Critical**\n"
                        if specific_year:
                            response += f"\n⚠️ **Warning:** {district} will be in Critical stage with {extraction_pct:.1f}% extraction.\n"
                    elif extraction_pct >= 70:
                        response += f"• Predicted Category: ⚡ **Semi-Critical**\n"
                        if specific_year:
                            response += f"\n⚡ **Caution:** {district} will be Semi-Critical with {extraction_pct:.1f}% extraction.\n"
                    else:
                        response += f"• Predicted Category: ✅ **Safe**\n"
                        if specific_year:
                            response += f"\n✅ **Good News:** {district} is predicted to maintain Safe status with {extraction_pct:.1f}% extraction.\n"
            
            # Add accuracy information
            if district in predictor.model_accuracies:
                avg_accuracy = predictor.get_model_accuracy(district)
                if avg_accuracy and avg_accuracy > 0:
                    response += f"\n🎯 **Model Accuracy: {avg_accuracy:.1f}%**"
            
            response += "\n📊 *Predictions based on advanced ML models (Random Forest, Gradient Boosting, Polynomial Regression) trained on historical data (2021-2025).*"
            return response
            
    elif db_result.get('type') == 'state_prediction':
        predictions = db_result.get('predictions')
        if predictions is not None and len(predictions) > 0:
            # Use LLM for state predictions
            if use_llm:
                pred_data = []
                for _, row in predictions.iterrows():
                    year_data = f"Year {int(row['Year'])}:"
                    for col in row.index:
                        if col not in ['Year', 'District'] and not pd.isna(row[col]):
                            if 'Recharge' in col:
                                year_data += f"\n  - Total State Recharge: {row[col]:,.2f} MCM"
                            elif 'Extractable' in col:
                                year_data += f"\n  - Total Extractable Resource: {row[col]:,.2f} MCM"
                            elif col == 'Total':
                                year_data += f"\n  - Total State Extraction: {row[col]:,.2f} MCM"
                    pred_data.append(year_data)
                
                predictions_text = "\n\n".join(pred_data)
                
                data_context = f"""Tamil Nadu State-Level Groundwater Predictions (2026-2030)
Scope: All 38 districts aggregated

FUTURE PREDICTIONS:
{predictions_text}

Context:
- These are state-level aggregated predictions
- Data represents sum of all 38 districts in Tamil Nadu
- Based on historical trends from 2021-2025
- ML models trained on district-level data with 90%+ accuracy

Note: For district-specific predictions with detailed breakdowns, ask about individual districts like "What will be Chennai's groundwater in 2030?"
"""
                
                llm_response = generate_llm_response(user_query, data_context)
                if llm_response:
                    return llm_response
            
            # Fallback template
            response = """**🔮 Tamil Nadu State-Level Future Predictions (2026-2030)**

Based on historical trends across all 38 districts:

"""
            for _, row in predictions.iterrows():
                year = int(row['Year'])
                response += f"\n**Year {year}:**\n"
                
                has_data = False
                for col in row.index:
                    if col not in ['Year', 'District'] and not pd.isna(row[col]):
                        has_data = True
                        if 'Recharge' in col:
                            response += f"• Total State Recharge: **{row[col]:,.2f} MCM**\n"
                        elif 'Extractable' in col:
                            response += f"• Total Extractable Resource: **{row[col]:,.2f} MCM**\n"
                        elif col == 'Total':
                            response += f"• Total State Extraction: **{row[col]:,.2f} MCM**\n"
                
                if not has_data:
                    response += "• Data being calculated...\n"
            
            response += "\n📊 *State-level predictions aggregate all 38 Tamil Nadu districts.*"
            response += "\n💡 *For district-specific predictions, ask: \"What will be Chennai's groundwater in 2030?\"*"
            return response
        else:
            return """**🔮 Future Predictions**

I can predict groundwater trends for:

• **Specific districts:** "What will be Chennai's groundwater in 2030?"
• **Any year 2026-2030:** "Predict Coimbatore groundwater for 2027"
• **State-level trends:** "Future groundwater trends for Tamil Nadu"

Which would you like to know?"""
    
    elif db_result['type'] == 'district_specific':
        data = db_result['data']
        district = db_result['district']
        
        # Try LLM response first
        if use_llm:
            data_context = f"""District: {district}
Current Year: 2025

Groundwater Metrics:
- Annual Recharge: {data['Total_Annual_Recharge']:,.2f} MCM
- Total Extraction: {data['Total_Extraction']:,.2f} MCM
- Extractable Resource: {data['Annual_Extractable_Resource']:,.2f} MCM
- Stage of Extraction: {data['Stage_Of_Extraction_Percent']:.2f}%
- Category: {data['Category']}

Recharge Breakdown:
- Monsoon (Rainfall): {data['Monsoon_Recharge_Rainfall']:,.2f} MCM
- Monsoon (Other Sources): {data['Monsoon_Recharge_Other_Sources']:,.2f} MCM
- Non-Monsoon (Rainfall): {data['Non_Monsoon_Recharge_Rainfall']:,.2f} MCM
- Non-Monsoon (Other Sources): {data['Non_Monsoon_Recharge_Other_Sources']:,.2f} MCM

Extraction by Sector:
- Irrigation: {data['Extraction_Irrigation']:,.2f} MCM
- Industrial: {data['Extraction_Industrial']:,.2f} MCM
- Domestic: {data['Extraction_Domestic']:,.2f} MCM

Category Guidelines:
- Safe: <70% extraction
- Semi-Critical: 70-90% extraction
- Critical: 90-100% extraction
- Over-Exploited: >100% extraction"""

            llm_response = generate_llm_response(user_query, data_context)
            if llm_response:
                return llm_response
        
        # Fallback to template-based response
        response = f"""**Groundwater Status for {district} District (2025)**

📊 **Key Metrics:**
- **Annual Recharge:** {data['Total_Annual_Recharge']:,.2f} MCM
- **Total Extraction:** {data['Total_Extraction']:,.2f} MCM
- **Extractable Resource:** {data['Annual_Extractable_Resource']:,.2f} MCM
- **Stage of Extraction:** {data['Stage_Of_Extraction_Percent']:.2f}%
- **Category:** **{data['Category']}**

💧 **Recharge Breakdown:**
- Monsoon (Rainfall): {data['Monsoon_Recharge_Rainfall']:,.2f} MCM
- Monsoon (Other Sources): {data['Monsoon_Recharge_Other_Sources']:,.2f} MCM
- Non-Monsoon (Rainfall): {data['Non_Monsoon_Recharge_Rainfall']:,.2f} MCM
- Non-Monsoon (Other Sources): {data['Non_Monsoon_Recharge_Other_Sources']:,.2f} MCM

🏭 **Extraction by Sector:**
- Irrigation: {data['Extraction_Irrigation']:,.2f} MCM
- Industrial: {data['Extraction_Industrial']:,.2f} MCM
- Domestic: {data['Extraction_Domestic']:,.2f} MCM

"""
        if data['Category'] == 'Over-Exploited':
            response += "\n⚠️ **Alert:** This district is classified as Over-Exploited (>100% extraction). Immediate conservation measures recommended."
        elif data['Category'] == 'Critical':
            response += "\n⚠️ **Warning:** This district is in Critical stage (90-100% extraction). Close monitoring required."
        elif data['Category'] == 'Semi-Critical':
            response += "\n⚡ **Caution:** This district is Semi-Critical (70-90% extraction). Sustainable management practices advised."
        else:
            response += "\n✅ **Status:** This district has Safe groundwater levels (<70% extraction)."
            
        return response
    
    elif db_result['type'] == 'category_filter':
        filtered_df = db_result['data']
        category = db_result.get('category', filtered_df['Category'].iloc[0] if len(filtered_df) > 0 else 'Unknown')
        
        response = f"""**Districts with {category} Groundwater Status**

Found **{len(filtered_df)}** district(s) in this category:

"""
        for idx, row in filtered_df.iterrows():
            response += f"- **{row['District_Name']}**: {row['Stage_Of_Extraction_Percent']:.2f}% extraction\n"
        
        return response
    
    elif db_result['type'] == 'comparison':
        comparison_df = db_result['data'].sort_values('Stage_Of_Extraction_Percent', ascending=False)
        
        response = f"""**District-wise Groundwater Comparison**

📊 **Top 5 Most Stressed Districts:**
"""
        for idx, row in comparison_df.head(5).iterrows():
            response += f"\n{idx+1}. **{row['District_Name']}** - {row['Stage_Of_Extraction_Percent']:.2f}% ({row['Category']})"
        
        response += "\n\n✅ **Top 5 Safest Districts:**\n"
        for idx, row in comparison_df.tail(5).iterrows():
            response += f"\n• **{row['District_Name']}** - {row['Stage_Of_Extraction_Percent']:.2f}% ({row['Category']})"
        
        return response
    
    elif db_result['type'] == 'summary':
        data = db_result['data']
        
        # Try LLM response first
        if use_llm:
            data_context = f"""Tamil Nadu Groundwater Summary (2025):

Overall Statistics:
- Total Annual Recharge: {data['total_recharge']:,.2f} MCM
- Total Extraction: {data['total_extraction']:,.2f} MCM
- Average Stage of Extraction: {data['avg_stage']:.2f}%
- Total Districts: {data['total_districts']}

District Categories:
- Safe: {data['safe_count']} districts (<70% extraction)
- Semi-Critical: {data['semi_critical_count']} districts (70-90% extraction)
- Critical: {data['critical_count']} districts (90-100% extraction)
- Over-Exploited: {data['over_exploited_count']} districts (>100% extraction)"""

            llm_response = generate_llm_response(user_query, data_context)
            if llm_response:
                return llm_response
        
        # Fallback to template
        response = f"""**Tamil Nadu Groundwater Summary (2025)**

📈 **Overall Statistics:**
- Total Annual Recharge: **{data['total_recharge']:,.2f} MCM**
- Total Extraction: **{data['total_extraction']:,.2f} MCM**
- Average Stage of Extraction: **{data['avg_stage']:.2f}%**

🎯 **District Categories:**
- ✅ Safe: **{data['safe_count']}** districts
- ⚡ Semi-Critical: **{data['semi_critical_count']}** districts
- ⚠️ Critical: **{data['critical_count']}** districts
- 🚨 Over-Exploited: **{data['over_exploited_count']}** districts

**Total Districts:** {data['safe_count'] + data['semi_critical_count'] + data['critical_count'] + data['over_exploited_count']}
"""
        return response
    
    elif db_result.get('type') == 'general':
        # Use LLM for general queries that don't match specific patterns
        if use_llm:
            # Provide general dataset context
            data_context = f"""You are INGRES Virtual Assistant for Tamil Nadu groundwater data.

User Query: {user_query}

Available Capabilities:
- 38 districts in Tamil Nadu with 2025 groundwater data
- ML-powered predictions for 2026-2030
- District categories: Safe, Semi-Critical, Critical, Over-Exploited
- Metrics: Recharge, Extraction, Stage of Extraction

Current Statistics:
- Safe districts: {len(df[df['Category'] == 'Safe'])}
- Semi-Critical: {len(df[df['Category'] == 'Semi-Critical'])}
- Critical: {len(df[df['Category'] == 'Critical'])}
- Over-Exploited: {len(df[df['Category'] == 'Over-Exploited'])}

Guidelines:
- If the user is asking about groundwater concepts, explain them clearly
- If they want general info, provide helpful overview
- If their query is vague, suggest specific things they can ask
- Don't dump all data - answer what they actually asked
- Be conversational and helpful"""

            llm_response = generate_llm_response(user_query, data_context)
            if llm_response:
                return llm_response
        
        return """I can help you with groundwater data for Tamil Nadu districts. You can ask me:

- **Current Status (2025):** "What's the groundwater status of Chennai?"
- **Future Predictions (2026-2030):** "What will be Chennai's groundwater in 2027?"
- **Critical Districts:** "Which districts are over-exploited?"
- **State Summary:** "Show me overall statistics"

What would you like to know?"""
    
    else:
        return """I can help you with groundwater data for Tamil Nadu districts. You can ask me:

- **Current Status (2025):** "What's the groundwater status of Chennai?"
- **Future Predictions (2026-2030):** "What will be Chennai's groundwater in 2027?"  
- **Critical Districts:** "Which districts are over-exploited?"
- **State Summary:** "Show me overall statistics"

What would you like to know?"""

def create_visualization(chart_type, df, selected_districts=None):
    """Create visualizations based on user request"""
    
    if chart_type == 'category_distribution':
        category_counts = df['Category'].value_counts()
        fig = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            title='Groundwater Category Distribution',
            color_discrete_map={
                'Safe': '#00cc66',
                'Semi-Critical': '#ffcc00',
                'Critical': '#ff9933',
                'Over-Exploited': '#ff3333'
            }
        )
        return fig
    
    elif chart_type == 'extraction_stage':
        fig = px.bar(
            df.sort_values('Stage_Of_Extraction_Percent', ascending=False).head(15),
            x='District_Name',
            y='Stage_Of_Extraction_Percent',
            title='Top 15 Districts by Extraction Stage',
            color='Category',
            color_discrete_map={
                'Safe': '#00cc66',
                'Semi-Critical': '#ffcc00',
                'Critical': '#ff9933',
                'Over-Exploited': '#ff3333'
            }
        )
        fig.add_hline(y=100, line_dash="dash", line_color="red", annotation_text="100% (Over-Exploitation)")
        fig.add_hline(y=90, line_dash="dash", line_color="orange", annotation_text="90% (Critical)")
        fig.add_hline(y=70, line_dash="dash", line_color="yellow", annotation_text="70% (Semi-Critical)")
        return fig
    
    elif chart_type == 'recharge_vs_extraction':
        fig = px.scatter(
            df,
            x='Total_Annual_Recharge',
            y='Total_Extraction',
            size='Stage_Of_Extraction_Percent',
            color='Category',
            hover_name='District_Name',
            title='Groundwater Recharge vs Extraction',
            labels={
                'Total_Annual_Recharge': 'Annual Recharge (MCM)',
                'Total_Extraction': 'Total Extraction (MCM)'
            },
            color_discrete_map={
                'Safe': '#00cc66',
                'Semi-Critical': '#ffcc00',
                'Critical': '#ff9933',
                'Over-Exploited': '#ff3333'
            }
        )
        # Add diagonal line (balance)
        max_val = max(df['Total_Annual_Recharge'].max(), df['Total_Extraction'].max())
        fig.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Balance Line',
            showlegend=True
        ))
        return fig

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🌊 INGRES Virtual Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">India Ground Water Resource Estimation System - Tamil Nadu 2025</p>', unsafe_allow_html=True)
    
    # Load data
    df = load_ingres_data()
    predictor = load_ml_predictor()
    
    # Sidebar
    with st.sidebar:
        # Header
        st.markdown('<div class="sidebar-header"><h2>🌊 INGRES Dashboard</h2></div>', unsafe_allow_html=True)
        
        # Language Selector
        st.markdown("### 🌐 Language / மொழி / भाषा")
        language_options = {
            'English': 'en',
            'தமிழ் (Tamil)': 'ta',
            'हिंदी (Hindi)': 'hi'
        }
        selected_language = st.selectbox(
            "Select Language",
            options=list(language_options.keys()),
            index=0,
            key='language_selector'
        )
        language_code = language_options[selected_language]
        
        # Initialize translator
        translator = get_translator()
        
        st.markdown("---")
        
        # Download Section for Policy Makers & Scientists
        st.markdown("### 📥 Download Data")
        st.markdown("*For Policy Makers & Scientists*")
        
        # Year selection for download
        download_year = st.selectbox(
            "Select Year",
            options=["All Years (2021-2025)", "2025", "2024", "2023", "2022", "2021"],
            key='download_year'
        )
        
        # Prepare download data based on selection
        if download_year == "All Years (2021-2025)":
            # Load all historical data
            download_df = predictor.historical_data if hasattr(predictor, 'historical_data') and predictor.historical_data is not None else df
            filename_prefix = "TN_Groundwater_2021-2025"
        else:
            year = int(download_year)
            if year == 2025:
                download_df = df
                filename_prefix = f"TN_Groundwater_{year}"
            else:
                # Filter historical data for specific year
                if hasattr(predictor, 'historical_data') and predictor.historical_data is not None:
                    download_df = predictor.historical_data[predictor.historical_data['Year'] == year]
                    filename_prefix = f"TN_Groundwater_{year}"
                else:
                    download_df = df
                    filename_prefix = f"TN_Groundwater_{year}"
        
        # Download format selection
        download_format = st.radio(
            "Format",
            options=["CSV", "Excel"],
            horizontal=True,
            key='download_format'
        )
        
        # Prepare download data
        if download_format == "CSV":
            csv_data = download_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📊 Download CSV",
                data=csv_data,
                file_name=f"{filename_prefix}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            # Create Excel file in memory
            from io import BytesIO
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                download_df.to_excel(writer, sheet_name='Groundwater Data', index=False)
            excel_data = buffer.getvalue()
            
            st.download_button(
                label="📊 Download Excel",
                data=excel_data,
                file_name=f"{filename_prefix}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        
        st.markdown("---")
        
        # Quick Stats
        st.markdown("### 📊 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Districts", len(df), delta="38 Districts")
            st.metric("✅ Safe", len(df[df['Category'] == 'Safe']), delta="Good", delta_color="normal")
        with col2:
            st.metric("⚠️ Over-Exploited", len(df[df['Category'] == 'Over-Exploited']), delta="High Risk", delta_color="inverse")
            st.metric("🔴 Critical", len(df[df['Category'] == 'Critical']), delta="Alert", delta_color="inverse")
        
        st.markdown("---")
        
        # Quick Queries
        st.markdown("### 🔍 Quick Actions")
        if st.button("📈 Show Summary", use_container_width=True):
            st.session_state.quick_query = "Show me the overall summary"
            st.rerun()
        if st.button("⚠️ Critical Districts", use_container_width=True):
            st.session_state.quick_query = "Which districts are critical or over-exploited?"
            st.rerun()
        if st.button("🔮 Future Predictions", use_container_width=True):
            st.session_state.quick_query = "Predict the future groundwater trends for Tamil Nadu"
            st.rerun()
        if st.button("📊 Visualizations", use_container_width=True):
            st.session_state.show_charts = True
            st.rerun()
        
        st.markdown("---")
        
        # Sample Questions
        st.markdown("### 💡 Ask Me About")
        st.markdown("""
        • Groundwater status of any district
        • Over-exploited & critical areas
        • Extraction stages & statistics
        • State-wide summary & trends
        • Recharge vs extraction data
        • **🔮 Future predictions (2026-2030)**
        """)
        
        st.markdown("---")
        st.markdown("<p style='text-align: center; color: #808080; font-size: 0.8rem;'>Powered by CGWB INGRES 2025</p>", unsafe_allow_html=True)
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.quick_query = None
        # Add welcome message
        st.session_state.messages.append({
            "role": "assistant",
            "content": """Welcome to INGRES Virtual Assistant! 👋

I can help you with groundwater data for Tamil Nadu (2025). Ask me about:
- District-wise groundwater status
- Critical and over-exploited areas
- Recharge and extraction statistics
- Trends and comparisons
- **🔮 Future predictions (2026-2030)**

What would you like to know?"""
        })
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Handle quick query
    if "quick_query" in st.session_state and st.session_state.quick_query:
        prompt = st.session_state.quick_query
        st.session_state.quick_query = None
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner('🤔 AI is thinking...'):
            # Query database
            db_result = query_database(prompt, df, predictor)
            
            # Generate response with language support
            response = generate_response(prompt, db_result, df, predictor, language_code, translator)
        
        # Add assistant response
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()
    
    # Chat input
    if prompt := st.chat_input("Ask about groundwater data..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Show thinking indicator and generate response
        with st.chat_message("assistant"):
            with st.spinner('🤔 AI is thinking...'):
                # Query database
                db_result = query_database(prompt, df, predictor)
                
                # Generate response with language support
                response = generate_response(prompt, db_result, df, predictor, language_code, translator)
            
            st.markdown(response)
            
            # Add visualizations if relevant
            if db_result['type'] == 'district_specific' and 'district' in db_result:
                district_name = db_result['district']
                district_data = df[df['District_Name'] == district_name].iloc[0]
                
                # Create a simple bar chart for the district
                col1, col2 = st.columns(2)
                with col1:
                    fig = go.Figure(data=[
                        go.Bar(name='Recharge', x=['Value'], y=[district_data['Total_Annual_Recharge']]),
                        go.Bar(name='Extraction', x=['Value'], y=[district_data['Total_Extraction']])
                    ])
                    fig.update_layout(title=f'{district_name} - Recharge vs Extraction', yaxis_title='MCM')
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Extraction by sector
                    sectors = ['Irrigation', 'Industrial', 'Domestic']
                    values = [
                        district_data['Extraction_Irrigation'],
                        district_data['Extraction_Industrial'],
                        district_data['Extraction_Domestic']
                    ]
                    fig = px.pie(values=values, names=sectors, title=f'{district_name} - Extraction by Sector')
                    st.plotly_chart(fig, use_container_width=True)
        
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Show visualizations section
    if 'show_charts' in st.session_state and st.session_state.show_charts:
        st.markdown("---")
        st.markdown("## 📊 Visualizations")
        
        tab1, tab2, tab3 = st.tabs(["Category Distribution", "Extraction Stages", "Recharge vs Extraction"])
        
        with tab1:
            fig = create_visualization('category_distribution', df)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            fig = create_visualization('extraction_stage', df)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            fig = create_visualization('recharge_vs_extraction', df)
            st.plotly_chart(fig, use_container_width=True)
        
        st.session_state.show_charts = False

if __name__ == "__main__":
    main()
