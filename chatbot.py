import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from ml_predictor import GroundwaterPredictor
import ollama
from difflib import SequenceMatcher
from deep_translator import GoogleTranslator

import os

# Load data
@st.cache_data
def load_ingres_data():
    """Load groundwater data and quality reports from cleaned Excel"""
    xl = pd.ExcelFile('data/INGRES_TamilNadu_Cleaned_2020_2025.xlsx')
    
    # Load primary 2025 data
    df = xl.parse('2025')
    df['District'] = df['District'].astype(str).str.strip().str.upper()
    
    # Load quality report/methodology notes
    quality_df = xl.parse('Data_Quality_Report')
    
    return df, quality_df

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
        prompt = f"""You are INGRES Virtual Assistant, an expert on groundwater data for Tamil Nadu, India.{lang_instruction}

User Question: {user_query}

Data Context (USE ONLY THIS DATA - DO NOT INVENT OR ASSUME ANY NUMBERS):
{data_context}

STRICT RULES:
- ONLY use numbers and facts from the Data Context above. NEVER make up statistics.
- If a number is not in the Data Context, do not state it.
- For greetings: respond warmly and briefly (2-3 sentences max).
- For data questions: directly answer with the exact figures from the Data Context.
- Use status indicators (✅ Safe, ⚡ Semi-Critical, ⚠️ Critical, 🚨 Over-Exploited) for groundwater categories.
- Include units (MCM for volume, % for percentages).
- Be concise and factual. Do not pad with disclaimers or suggestions to contact authorities.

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
    districts = df['District'].tolist()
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
        match = df[df['District'].str.upper() == found_district.upper()]
        if match.empty:
            match = df[df['District'].str.upper().str.contains(found_district.upper(), na=False)]
        if not match.empty:
            district_data = match.iloc[0]
            result = {
                'type': 'district_specific',
                'district': district_data['District'],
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
                'avg_stage': df['Stage_of_Extraction_Pct'].mean(),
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
            'data': df[['District', 'Total_Annual_Recharge', 'Total_Extraction',
                       'Stage_of_Extraction_Pct', 'Category']]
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
                # Build structured prediction rows
                pred_rows = []
                for _, row in predictions.iterrows():
                    yr = int(row['Year'])
                    parts = [f"Year {yr}:"]
                    for col in row.index:
                        if col in ('Year', 'District') or pd.isna(row[col]):
                            continue
                        if 'Recharge' in col:
                            parts.append(f"  Recharge={row[col]:,.1f} MCM")
                        elif 'Extractable' in col:
                            parts.append(f"  Extractable={row[col]:,.1f} MCM")
                        elif col == 'Total' or col == 'Total_Extraction':
                            parts.append(f"  Extraction={row[col]:,.1f} MCM")
                        elif 'Extraction(%)' in col or 'Stage' in col:
                            pct = row[col]
                            if pct >= 100:
                                cat = "Over-Exploited"
                            elif pct >= 90:
                                cat = "Critical"
                            elif pct >= 70:
                                cat = "Semi-Critical"
                            else:
                                cat = "Safe"
                            parts.append(f"  Stage={pct:.1f}% ({cat})")
                    pred_rows.append(" | ".join(parts))
                predictions_text = "\n".join(pred_rows)

                # Historical stage column (standard name)
                historical_text = ""
                if historical is not None and len(historical) > 0:
                    hist_stage_col = next(
                        (c for c in historical.columns if 'Stage' in c or 'Extraction(%)' in c), None
                    )
                    if hist_stage_col:
                        hist_lines = [
                            f"  {int(r['Year'])}: {r[hist_stage_col]:.1f}%"
                            for _, r in historical.iterrows()
                            if not pd.isna(r.get(hist_stage_col))
                        ]
                        if hist_lines:
                            historical_text = "\nHistorical extraction stages:\n" + "\n".join(hist_lines)

                target_yr_txt = str(specific_year) if specific_year else "2026 to 2030"

                data_context = f"""TASK: Present groundwater prediction results for {district} district, year {target_yr_txt}.

MACHINE LEARNING PREDICTION RESULTS (DO NOT IGNORE THESE):
{predictions_text}
{historical_text}

INSTRUCTION: Using ONLY the numbers above, write a clear summary of what the predictions show.
List every year's Stage percentage and its category. Do NOT greet the user. Start directly with the data."""

                llm_response = generate_llm_response(user_query, data_context, model="llama3.2:1b")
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
- Stage of Extraction: {data['Stage_of_Extraction_Pct']:.2f}%
- Category: {data['Category']}

Recharge Breakdown:
- Monsoon (Rainfall): {data['Monsoon_Rainfall_Recharge']:,.2f} MCM
- Monsoon (Other Sources): {data['Monsoon_Other_Recharge']:,.2f} MCM
- Non-Monsoon (Rainfall): {data['NonMonsoon_Rainfall_Recharge']:,.2f} MCM
- Non-Monsoon (Other Sources): {data['NonMonsoon_Other_Recharge']:,.2f} MCM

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
- **Stage of Extraction:** {data['Stage_of_Extraction_Pct']:.2f}%
- **Category:** **{data['Category']}**

💧 **Recharge Breakdown:**
- Monsoon (Rainfall): {data['Monsoon_Rainfall_Recharge']:,.2f} MCM
- Monsoon (Other Sources): {data['Monsoon_Other_Recharge']:,.2f} MCM
- Non-Monsoon (Rainfall): {data['NonMonsoon_Rainfall_Recharge']:,.2f} MCM
- Non-Monsoon (Other Sources): {data['NonMonsoon_Other_Recharge']:,.2f} MCM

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
        
        # Build district list for LLM context
        district_lines = []
        for _, row in filtered_df.iterrows():
            district_lines.append(
                f"  - {row['District']}: {row['Stage_of_Extraction_Pct']:.2f}% extraction"
            )
        district_list_text = "\n".join(district_lines)
        
        # Try LLM response
        if use_llm:
            data_context = f"""Category: {category} Groundwater Districts
Total found: {len(filtered_df)} districts

Districts in this category with extraction percentages:
{district_list_text}

Category thresholds:
- Safe: <70% | Semi-Critical: 70-90% | Critical: 90-100% | Over-Exploited: >100%

Present all {len(filtered_df)} districts clearly. Use the exact names and percentages above.
Add a brief interpretation of what this category means for water security."""

            llm_response = generate_llm_response(user_query, data_context, language=language)
            if llm_response:
                return llm_response
        
        # Fallback template
        response = f"""**Districts with {category} Groundwater Status**

Found **{len(filtered_df)}** district(s) in this category:

"""
        for idx, row in filtered_df.iterrows():
            response += f"- **{row['District']}**: {row['Stage_of_Extraction_Pct']:.2f}% extraction\n"
        
        return response
    
    elif db_result['type'] == 'comparison':
        comparison_df = db_result['data'].sort_values('Stage_of_Extraction_Pct', ascending=False)
        
        response = """**District-wise Groundwater Comparison**

📊 **Top 5 Most Stressed Districts:**
"""
        for i, (_, row) in enumerate(comparison_df.head(5).iterrows(), 1):
            response += f"\n{i}. **{row['District']}** - {row['Stage_of_Extraction_Pct']:.2f}% ({row['Category']})"
        
        response += "\n\n✅ **Top 5 Safest Districts:**\n"
        for _, row in comparison_df.tail(5).iterrows():
            response += f"\n• **{row['District']}** - {row['Stage_of_Extraction_Pct']:.2f}% ({row['Category']})"
        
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
            df.sort_values('Stage_of_Extraction_Pct', ascending=False).head(15),
            x='District',
            y='Stage_of_Extraction_Pct',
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
            size='Stage_of_Extraction_Pct',
            color='Category',
            hover_name='District',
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
    # Page configuration
    st.set_page_config(
        page_title="INGRES Virtual Assistant",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for Professional Scientific UI
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8 !important; /* Vivid Light Blue for all themes */
        text-align: left;
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #94a3b8 !important;
        text-align: left;
        margin-bottom: 2rem;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 1rem;
    }
    
    /* Professional Chat Styling */
    .stChatMessage {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        color: #1e293b !important;
    }
    
    .stChatMessage [data-testid="stMarkdownContainer"] p {
        color: #1e293b !important;
    }
    
    /* Research Dashboard Cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        color: #0f172a !important;
    }
    
    .metric-card h1, .metric-card h2, .metric-card h3, .metric-card p {
        color: #0f172a !important;
    }
    
    /* Sidebar Overhaul */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] h3 {
        color: #38bdf8 !important;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 2rem;
    }
    
    /* Tab Styling Overhaul */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #64748b !important; /* Force visible color for inactive tabs */
    }
    .stTabs [aria-selected="true"] {
        background-color: #f1f5f9 !important;
        border-bottom: 2px solid #38bdf8 !important;
        color: #0ea5e9 !important;
        font-weight: 600;
    }

    .sidebar-header {
        background: #1e293b;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        border-left: 4px solid #38bdf8;
    }
    .sidebar-header h2 {
        color: #f8fafc;
        margin: 0;
        font-size: 1.1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

    # Header
    st.markdown('<h1 class="main-header">🌊 INGRES Research & Policy Portal</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Institutional Ground Water Resource Estimation System | Tamil Nadu 2025 Analytical Suite</p>', unsafe_allow_html=True)
    
    # Load data
    df, quality_df = load_ingres_data()
    predictor = load_ml_predictor()
    
    # Sidebar: Analytical Tools
    with st.sidebar:
        st.markdown('<div class="sidebar-header"><h2>📊 Research Controls</h2></div>', unsafe_allow_html=True)
        
        # Language Selector
        st.markdown("### 🌐 Localization")
        language_options = {'English': 'en', 'தமிழ் (Tamil)': 'ta', 'हिंदी (Hindi)': 'hi'}
        selected_language = st.selectbox("Interface Language", options=list(language_options.keys()), index=0)
        language_code = language_options[selected_language]
        translator = get_translator()
        
        st.markdown("---")
        
        # Advanced Data Export
        st.markdown("### 📥 Data Export Portal")
        download_year = st.selectbox("Dataset Year", options=["All Years (2021-2025)", "2025", "2024", "2023", "2022", "2021"])
        
        # Prepare download data
        if download_year == "All Years (2021-2025)":
            download_df = predictor.historical_data if hasattr(predictor, 'historical_data') and predictor.historical_data is not None else df
            filename_prefix = "TN_Groundwater_2021_2025"
        else:
            year = int(download_year)
            if year == 2025:
                download_df = df
            else:
                download_df = predictor.historical_data[predictor.historical_data['Year'] == year] if hasattr(predictor, 'historical_data') else df
            filename_prefix = f"TN_Groundwater_{year}"
        
        export_col1, export_col2 = st.columns(2)
        with export_col1:
            csv_data = download_df.to_csv(index=False).encode('utf-8')
            st.download_button("Export CSV", data=csv_data, file_name=f"{filename_prefix}.csv", mime="text/csv", use_container_width=True)
        with export_col2:
            from io import BytesIO
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                download_df.to_excel(writer, sheet_name='Groundwater_Data', index=False)
            st.download_button("Export Excel", data=buffer.getvalue(), file_name=f"{filename_prefix}.xlsx", use_container_width=True)
            
        st.markdown("---")
        
        # Scientific Summary Metrics
        st.markdown("### 📈 Executive Summary")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric("Districts Active", len(df))
            st.metric("✅ Safe", len(df[df['Category'] == 'Safe']))
        with m_col2:
            st.metric("🚨 Critical+", len(df[df['Category'].isin(['Critical', 'Over-Exploited'])]))
            st.metric("Avg Extraction", f"{df['Stage_of_Extraction_Pct'].mean():.1f}%")
            
        st.markdown("---")
        st.markdown("<p style='text-align: center; color: #64748b; font-size: 0.8rem;'>Official INGRES Policy Support Tool v2.0</p>", unsafe_allow_html=True)

    # Main Content Area with Tabs
    tab_assistant, tab_dashboard, tab_transparency = st.tabs([
        "💬 Policy Assistant", 
        "📊 Research Dashboard", 
        "🔍 Data Transparency"
    ])

    with tab_assistant:
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
            st.session_state.messages.append({
                "role": "assistant", 
                "content": "Welcome to the INGRES Research Portal. I am your AI assistant for groundwater policy analysis. How can I help you explore the 2021-2030 dataset today?"
            })

        # Use a container for the conversation to ensure it stays above the input bar
        chat_container = st.container()

        # Handle Chat Input at the absolute bottom of the script logic
        prompt = st.chat_input("Analyze groundwater data...", key="main_chat_input")

        # Render everything inside the container (above the input bar)
        with chat_container:
            # 1. Display existing history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    
                    # Persistent Visualizations
                    if message.get("metadata") and "district" in message["metadata"]:
                        district_name = message["metadata"]["district"]
                        try:
                            d_data = df[df['District'] == district_name].iloc[0]
                            vcol1, vcol2 = st.columns(2)
                            with vcol1:
                                fig = go.Figure(data=[
                                    go.Bar(name='Recharge', x=['Resources'], y=[d_data['Total_Annual_Recharge']], marker_color='#38bdf8'),
                                    go.Bar(name='Extraction', x=['Resources'], y=[d_data['Total_Extraction']], marker_color='#ef4444')
                                ])
                                fig.update_layout(title=f'{district_name}: Resource Balance (MCM)', height=350, margin=dict(l=20, r=20, t=40, b=20))
                                st.plotly_chart(fig, use_container_width=True, key=f"recharge_{district_name}_{st.session_state.messages.index(message)}")
                            with vcol2:
                                sectors = ['Irrigation', 'Industrial', 'Domestic']
                                vals = [d_data['Extraction_Irrigation'], d_data['Extraction_Industrial'], d_data['Extraction_Domestic']]
                                fig = px.pie(values=vals, names=sectors, title=f'{district_name}: Sectoral Usage', hole=0.4)
                                fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
                                st.plotly_chart(fig, use_container_width=True, key=f"sector_{district_name}_{st.session_state.messages.index(message)}")
                        except Exception as e:
                            st.error(f"Error rendering visualization: {e}")

            # 2. Process and render NEW turn (if prompt caught)
            if prompt:
                # Add user message to state and display
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate and display assistant response
                with st.chat_message("assistant"):
                    with st.spinner('Analyzing scientific records...'):
                        db_result = query_database(prompt, df, predictor)
                        response = generate_response(prompt, db_result, df, predictor, language_code, translator)
                        st.markdown(response)
                        
                        # Capture metadata for visualizations to persist
                        metadata = {}
                        if db_result.get('type') == 'district_specific' and 'district' in db_result:
                            metadata['district'] = db_result['district']
                            # Immediate render for the active turn
                            district_name = metadata['district']
                            d_data = df[df['District'] == district_name].iloc[0]
                            vcol1, vcol2 = st.columns(2)
                            with vcol1:
                                fig = go.Figure(data=[
                                    go.Bar(name='Recharge', x=['Resources'], y=[d_data['Total_Annual_Recharge']], marker_color='#38bdf8'),
                                    go.Bar(name='Extraction', x=['Resources'], y=[d_data['Total_Extraction']], marker_color='#ef4444')
                                ])
                                fig.update_layout(title=f'{district_name}: Resource Balance (MCM)', height=350, margin=dict(l=20, r=20, t=40, b=20))
                                st.plotly_chart(fig, use_container_width=True)
                            with vcol2:
                                sectors = ['Irrigation', 'Industrial', 'Domestic']
                                vals = [d_data['Extraction_Irrigation'], d_data['Extraction_Industrial'], d_data['Extraction_Domestic']]
                                fig = px.pie(values=vals, names=sectors, title=f'{district_name}: Sectoral Usage', hole=0.4)
                                fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
                                st.plotly_chart(fig, use_container_width=True)
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "metadata": metadata
                        })
                st.rerun()

    with tab_dashboard:
        st.markdown("### 📊 Scientific Research Dashboard")
        
        # Row 1: Key Performance Indicators
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <p style="margin:0; font-size:1rem; color:#64748b; font-weight:500;">Total Annual Recharge</p>
                <h1 style="margin:0.5rem 0; color:#0f172a; font-size:2.5rem;">{df['Total_Annual_Recharge'].sum()/1000:.1f}k</h1>
                <p style="margin:0; font-size:0.9rem; color:#94a3b8;">MCM (State-wide)</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <p style="margin:0; font-size:1rem; color:#64748b; font-weight:500;">Total Annual Extraction</p>
                <h1 style="margin:0.5rem 0; color:#0f172a; font-size:2.5rem;">{df['Total_Extraction'].sum()/1000:.1f}k</h1>
                <p style="margin:0; font-size:0.9rem; color:#94a3b8;">MCM (State-wide)</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <p style="margin:0; font-size:1rem; color:#64748b; font-weight:500;">State Stress Index</p>
                <h1 style="margin:0.5rem 0; color:#0f172a; font-size:2.5rem;">{df['Stage_of_Extraction_Pct'].mean():.1f}%</h1>
                <p style="margin:0; font-size:0.9rem; color:#94a3b8;">Avg Extraction Stage</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        
        # Row 2: Geospatial Stress & Trend
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.markdown("#### 🚨 Top 10 High-Stress Districts")
            top_stressed = df.sort_values('Stage_of_Extraction_Pct', ascending=False).head(10)
            fig = px.bar(top_stressed, x='District', y='Stage_of_Extraction_Pct', color='Stage_of_Extraction_Pct',
                         color_continuous_scale='Reds', labels={'Stage_of_Extraction_Pct': 'Stress %'})
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        with col_right:
            st.markdown("#### 📈 State-Level Recharge vs Extraction")
            if hasattr(predictor, 'historical_data') and predictor.historical_data is not None:
                hist_summary = predictor.historical_data.groupby('Year')[['Total_Annual_Recharge', 'Total_Extraction']].sum().reset_index()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hist_summary['Year'], y=hist_summary['Total_Annual_Recharge'], name='Recharge', line=dict(color='#10b981', width=3)))
                fig.add_trace(go.Scatter(x=hist_summary['Year'], y=hist_summary['Total_Extraction'], name='Extraction', line=dict(color='#ef4444', width=3)))
                fig.update_layout(height=400, yaxis_title="MCM", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        
        # Row 3: Full Analytical Table
        st.markdown("#### 🔬 Detailed District-Wise Resource Audit")
        search_query = st.text_input("Filter by District Name", "")
        filter_df = df[df['District'].str.contains(search_query.upper())]
        st.dataframe(
            filter_df[['District', 'Total_Annual_Recharge', 'Total_Extraction', 'Stage_of_Extraction_Pct', 'Category']],
            use_container_width=True,
            hide_index=True
        )

    with tab_transparency:
        st.markdown("### 🔍 Data Transparency & Methodology")
        st.info("This section documents the dataset provenance, cleaning procedures, and modeling logic used by the INGRES platform.")
        
        st.markdown("#### 📝 Data Cleaning & Audit Logs")
        if not quality_df.empty:
            st.table(quality_df)
        else:
            st.warning("Data Quality Report sheet not found in source Excel.")
            
        st.markdown("#### 🤖 ML Modeling Documentation")
        with st.expander("View Logic for 2026-2030 Projections"):
            st.write("""
            The future projections are generated using a **Polynomial-Ridge Regression pipeline**:
            - **Model Selection**: For each district, the system evaluates Polynomial degrees 1 through 3.
            - **Validation**: Leave-One-Out Cross-Validation (LOO-CV) is used to prevent overfitting on the small time-series (n=5).
            - **Regularization**: Ridge (L2) regularization is applied to ensure stability during future extrapolation.
            - **Features**: Projections include year-based trends for Recharge, Extraction, and Stage percentages.
            """)

if __name__ == "__main__":
    main()
