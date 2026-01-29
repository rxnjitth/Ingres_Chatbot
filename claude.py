"""
INGRES ChatBot with Claude AI Integration
Production-ready version with Anthropic Claude API
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from anthropic import Anthropic
import os
import json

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
except (ImportError, AttributeError):
    pass

# Initialize Anthropic client
@st.cache_resource
def get_anthropic_client():
    """Initialize Anthropic API client"""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        return Anthropic(api_key=api_key)
    return None

# Load data
@st.cache_data
def load_ingres_data():
    """Load the INGRES groundwater data"""
    try:
        df = pd.read_csv('/home/claude/ingres_tamilnadu_2025.csv')
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please run parse_ingres_data.py first.")
        return None

def extract_query_intent(user_query):
    """Extract intent and entities from user query"""
    query_lower = user_query.lower()
    
    intent = {
        'type': 'general',
        'district': None,
        'category': None,
        'data_type': None,
        'comparison': False
    }
    
    # Detect query type
    if any(word in query_lower for word in ['status', 'condition', 'situation']):
        intent['data_type'] = 'status'
    elif any(word in query_lower for word in ['extraction', 'withdraw', 'use']):
        intent['data_type'] = 'extraction'
    elif any(word in query_lower for word in ['recharge', 'rainfall', 'monsoon']):
        intent['data_type'] = 'recharge'
    elif any(word in query_lower for word in ['summary', 'total', 'overall', 'statistics']):
        intent['type'] = 'summary'
    
    # Detect category
    if 'over-exploited' in query_lower or 'overexploited' in query_lower:
        intent['category'] = 'Over-Exploited'
        intent['type'] = 'category'
    elif 'critical' in query_lower:
        intent['category'] = 'Critical'
        intent['type'] = 'category'
    elif 'semi-critical' in query_lower or 'semicritical' in query_lower:
        intent['category'] = 'Semi-Critical'
        intent['type'] = 'category'
    elif 'safe' in query_lower:
        intent['category'] = 'Safe'
        intent['type'] = 'category'
    
    # Detect comparison
    if any(word in query_lower for word in ['compare', 'comparison', 'vs', 'versus', 'difference']):
        intent['comparison'] = True
    
    return intent

def query_database(intent, df):
    """Query database based on extracted intent"""
    
    if intent['type'] == 'district':
        district_data = df[df['District_Name'].str.lower() == intent['district'].lower()]
        if not district_data.empty:
            return {
                'type': 'district',
                'data': district_data.iloc[0].to_dict(),
                'district': district_data.iloc[0]['District_Name']
            }
    
    elif intent['type'] == 'category':
        filtered = df[df['Category'] == intent['category']]
        return {
            'type': 'category',
            'category': intent['category'],
            'data': filtered
        }
    
    elif intent['type'] == 'summary':
        return {
            'type': 'summary',
            'data': {
                'total_districts': len(df),
                'total_recharge': df['Total_Annual_Recharge'].sum(),
                'total_extraction': df['Total_Extraction'].sum(),
                'avg_stage': df['Stage_Of_Extraction_Percent'].mean(),
                'safe': len(df[df['Category'] == 'Safe']),
                'semi_critical': len(df[df['Category'] == 'Semi-Critical']),
                'critical': len(df[df['Category'] == 'Critical']),
                'over_exploited': len(df[df['Category'] == 'Over-Exploited'])
            }
        }
    
    return {'type': 'general', 'data': df}

def generate_claude_response(user_query, db_result, df):
    """Generate response using Claude AI"""
    
    client = get_anthropic_client()
    
    if client is None:
        # Fallback to template-based responses
        return generate_template_response(user_query, db_result, df)
    
    # Prepare context for Claude
    context = {
        'query': user_query,
        'db_result_type': db_result['type'],
        'data': {}
    }
    
    if db_result['type'] == 'district':
        context['data'] = db_result['data']
    elif db_result['type'] == 'category':
        context['data'] = {
            'category': db_result['category'],
            'districts': db_result['data'][['District_Name', 'Stage_Of_Extraction_Percent']].to_dict('records')
        }
    elif db_result['type'] == 'summary':
        context['data'] = db_result['data']
    
    system_prompt = """You are INGRES Virtual Assistant, an AI assistant for India's Ground Water Resource Estimation System.

Your role:
- Help users understand groundwater data for Indian states and districts
- Explain technical terms in simple language
- Provide actionable insights based on the data
- Highlight critical situations that need attention

Data categories:
- Safe: Extraction stage < 70%
- Semi-Critical: 70-90%
- Critical: 90-100%
- Over-Exploited: > 100%

Guidelines:
- Be concise but informative
- Use bullet points for clarity
- Include specific numbers and percentages
- Add relevant warnings for critical situations
- Suggest conservation measures when appropriate"""

    try:
        message = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=1024,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": f"""User Question: {user_query}

Database Context: {json.dumps(context, indent=2)}

Please provide a clear, helpful response based on this data."""
                }
            ]
        )
        
        return message.content[0].text
        
    except Exception as e:
        st.error(f"Error generating AI response: {str(e)}")
        return generate_template_response(user_query, db_result, df)

def generate_template_response(user_query, db_result, df):
    """Fallback template-based response generator"""
    
    if db_result['type'] == 'district':
        data = db_result['data']
        district = db_result['district']
        
        response = f"""**Groundwater Status: {district} District (2025)**

📊 **Overview:**
- Annual Recharge: {data['Total_Annual_Recharge']:,.2f} MCM
- Total Extraction: {data['Total_Extraction']:,.2f} MCM
- Extraction Stage: {data['Stage_Of_Extraction_Percent']:.2f}%
- Category: **{data['Category']}**

💧 **Extraction by Sector:**
- Irrigation: {data['Extraction_Irrigation']:,.2f} MCM ({data['Extraction_Irrigation']/data['Total_Extraction']*100:.1f}%)
- Domestic: {data['Extraction_Domestic']:,.2f} MCM ({data['Extraction_Domestic']/data['Total_Extraction']*100:.1f}%)
- Industrial: {data['Extraction_Industrial']:,.2f} MCM ({data['Extraction_Industrial']/data['Total_Extraction']*100:.1f}%)
"""
        
        if data['Category'] == 'Over-Exploited':
            response += "\n⚠️ **ALERT:** Over-exploitation detected. Immediate conservation required."
        elif data['Category'] == 'Critical':
            response += "\n⚠️ **WARNING:** Critical stage. Enhanced monitoring needed."
        
        return response
    
    elif db_result['type'] == 'category':
        category = db_result['category']
        districts = db_result['data']
        
        response = f"""**{category} Districts in Tamil Nadu**

Found {len(districts)} districts:

"""
        for idx, row in districts.iterrows():
            response += f"- **{row['District_Name']}**: {row['Stage_Of_Extraction_Percent']:.1f}%\n"
        
        return response
    
    elif db_result['type'] == 'summary':
        data = db_result['data']
        
        response = f"""**Tamil Nadu Groundwater Summary (2025)**

📈 **Overall Statistics:**
- Total Districts: {data['total_districts']}
- Total Recharge: {data['total_recharge']:,.0f} MCM
- Total Extraction: {data['total_extraction']:,.0f} MCM
- Average Extraction Stage: {data['avg_stage']:.1f}%

🎯 **District Categories:**
- ✅ Safe: {data['safe']} ({data['safe']/data['total_districts']*100:.1f}%)
- ⚡ Semi-Critical: {data['semi_critical']} ({data['semi_critical']/data['total_districts']*100:.1f}%)
- ⚠️ Critical: {data['critical']} ({data['critical']/data['total_districts']*100:.1f}%)
- 🚨 Over-Exploited: {data['over_exploited']} ({data['over_exploited']/data['total_districts']*100:.1f}%)
"""
        return response
    
    return "I can help you with groundwater data. Try asking about a specific district or category."

def create_district_chart(district_data):
    """Create visualization for a specific district"""
    
    # Recharge vs Extraction
    fig1 = go.Figure(data=[
        go.Bar(name='Recharge', x=['Monsoon', 'Non-Monsoon'], 
               y=[district_data['Monsoon_Recharge_Rainfall'] + district_data['Monsoon_Recharge_Other_Sources'],
                  district_data['Non_Monsoon_Recharge_Rainfall'] + district_data['Non_Monsoon_Recharge_Other_Sources']]),
        go.Bar(name='Available', x=['Total'], y=[district_data['Annual_Extractable_Resource']])
    ])
    fig1.update_layout(title='Groundwater Recharge', barmode='group', height=300)
    
    # Extraction by sector
    fig2 = go.Figure(data=[
        go.Pie(labels=['Irrigation', 'Domestic', 'Industrial'],
               values=[district_data['Extraction_Irrigation'],
                      district_data['Extraction_Domestic'],
                      district_data['Extraction_Industrial']])
    ])
    fig2.update_layout(title='Extraction by Sector', height=300)
    
    return fig1, fig2

def main():
    # Header
    st.markdown("# 🌊 INGRES Virtual Assistant")
    st.markdown("### India Ground Water Resource Estimation System")
    st.markdown("---")
    
    # Load data
    df = load_ingres_data()
    if df is None:
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Dashboard")
        
        # Quick stats
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Districts", len(df))
            st.metric("Safe", len(df[df['Category'] == 'Safe']))
        with col2:
            st.metric("Over-Exploited", len(df[df['Category'] == 'Over-Exploited']))
            st.metric("Avg Extraction", f"{df['Stage_Of_Extraction_Percent'].mean():.1f}%")
        
        st.markdown("---")
        
        # District selector
        st.markdown("### 🔍 Quick Search")
        selected_district = st.selectbox(
            "Select District",
            [""] + sorted(df['District_Name'].tolist())
        )
        
        if selected_district and st.button("Get Info"):
            st.session_state.messages.append({
                "role": "user",
                "content": f"What is the groundwater status of {selected_district}?"
            })
            st.rerun()
        
        st.markdown("---")
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        if st.button("📊 State Summary"):
            st.session_state.messages.append({
                "role": "user",
                "content": "Show me the overall summary for Tamil Nadu"
            })
            st.rerun()
        
        if st.button("⚠️ Critical Areas"):
            st.session_state.messages.append({
                "role": "user",
                "content": "Which districts are critical or over-exploited?"
            })
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 💡 Example Queries")
        st.markdown("""
        - Status of Chennai district
        - Show over-exploited areas
        - Compare Salem and Coimbatore
        - What's the extraction in Vellore?
        """)
        
        # API status
        st.markdown("---")
        client = get_anthropic_client()
        if client:
            st.success("🤖 AI Mode: Active")
        else:
            st.warning("📝 Template Mode")
    
    # Initialize chat
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "👋 Welcome! I'm your INGRES assistant. Ask me about groundwater data for Tamil Nadu districts."
            }
        ]
    
    # Display messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about groundwater data..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Process query
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                # Extract district name from query
                prompt_lower = prompt.lower()
                districts = df['District_Name'].tolist()
                found_district = None
                
                for district in districts:
                    if district.lower() in prompt_lower:
                        found_district = district
                        break
                
                # Build intent
                intent = extract_query_intent(prompt)
                if found_district:
                    intent['type'] = 'district'
                    intent['district'] = found_district
                
                # Query database
                db_result = query_database(intent, df)
                
                # Generate response
                response = generate_claude_response(prompt, db_result, df)
                
                st.markdown(response)
                
                # Add visualizations for district queries
                if db_result['type'] == 'district':
                    col1, col2 = st.columns(2)
                    fig1, fig2 = create_district_chart(db_result['data'])
                    with col1:
                        st.plotly_chart(fig1, use_container_width=True)
                    with col2:
                        st.plotly_chart(fig2, use_container_width=True)
        
        # Save response
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()