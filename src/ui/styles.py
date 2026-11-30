
def load_custom_css():
    import streamlit as st

    st.markdown(
        """
        <style>

        /* Global application */
        .stApp {
            background: #F7F8F5;
            color: #202B25;
        }

        /* Force readable text throughout */
        .stApp,
        .stApp p,
        .stApp label,
        .stApp span,
        .stApp div,
        .stApp h1,
        .stApp h2,
        .stApp h3 {
            color: #202B25;
        }

        /* Main content */
        .block-container {
            max-width: 1150px;
            padding-top: 3rem;
            padding-bottom: 5rem;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #EAF0EA;
            border-right: 1px solid #D5E0D6;
        }

        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #34483C !important;
        }

        /* Sidebar metrics */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DCE5DC;
            border-radius: 12px;
            padding: 14px;
        }

        /* Buttons */
        .stButton > button {
            background: #176B50;
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            min-height: 42px;
        }

        .stButton > button p {
            color: #FFFFFF !important;
        }

        .stButton > button:hover {
            background: #12563F;
            border: none;
        }

        /* Chat input */
        [data-testid="stChatInput"] {
            background: #FFFFFF;
            border: 1px solid #C9D8CC;
            border-radius: 14px;
        }

        [data-testid="stChatInput"] textarea {
            color: #202B25 !important;
        }

        /* Chat messages */
        [data-testid="stChatMessage"] {
            background: #FFFFFF;
            border: 1px solid #E1E8E1;
            border-radius: 14px;
            padding: 16px;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #DCE5DC;
            border-radius: 12px;
        }

        /* Hide Streamlit toolbar */
        [data-testid="stToolbar"] {
            background: transparent;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )
