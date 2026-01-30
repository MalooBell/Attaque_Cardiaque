import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Prédiction Insuffisance Cardiaque | MALOO BELL",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)
# --- DÉFINITION DE LA CLASSE (Indispensable pour charger le modèle) ---
class CustomThresholdNB(BaseEstimator, ClassifierMixin):
    def __init__(self, model, threshold=0.5):
        self.model = model
        self.threshold = threshold
        self.classes_ = getattr(model, "classes_", None)

    def fit(self, X, y):
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict(self, X):
        # Récupération des probabilités de la classe positive (1: Décès)
        probs = self.model.predict_proba(X)[:, 1]
        # Application du seuil personnalisé
        return (probs >= self.threshold).astype(int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

# --- INJECTION CSS & HTML (DESIGN PERSONNALISÉ) ---
st.markdown("""
<style>
    /* IMPORT DE POLICE MODERNE */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

    /* RÉINITIALISATION ET FOND GÉNÉRAL (MODE SOMBRE) */
    .stApp {
        background-color: #0E1117;
        font-family: 'Poppins', sans-serif;
    }

    /* COULEURS DES TEXTES */
    h1, h2, h3, h4, h5, h6, p, li, span {
        color: #FAFAFA !important;
    }
    
    /* PERSONNALISATION DE LA SIDEBAR */
    section[data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }
    
    /* ANIMATION DE LIGNE ECG (BATTEMENT DE CŒUR) */
    .heart-rate {
        width: 100%;
        height: 70px;
        position: relative;
        background-color: #0E1117;
        overflow: hidden;
        border-bottom: 2px solid #D32F2F;
        margin-bottom: 20px;
    }
    .fade-in {
        position: absolute;
        width: 100%;
        height: 100%;
        background-color: #0E1117;
        top: 0;
        right: 0;
        animation: heartRateIn 2.5s linear infinite;
    }
    .heart-line {
        width: 100%;
        height: 100%;
        position: absolute;
        top: 0;
        left: 0;
        background: url('https://upload.wikimedia.org/wikipedia/commons/9/9e/ECG_Heart_Rate.svg') repeat-x;
        background-size: contain;
        opacity: 0.8;
    }
    @keyframes heartRateIn {
        0% { width: 100%; }
        50% { width: 0%; }
        100% { width: 0%; }
    }

    /* STYLES DES MÉTRIQUES (BOÎTES) */
    div[data-testid="stMetric"] {
        background-color: #21262D;
        border: 1px solid #30363D;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #D32F2F; /* Rouge médical */
        color: white;
    }
    div[data-testid="stMetricLabel"] {
        color: #B0B8C4 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #FF5252 !important; /* Rouge clair pour les chiffres */
    }

    /* STYLES DES ONGLETS (TABS) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #161B22;
        border-radius: 4px;
        color: #C9D1D9;
        border: 1px solid #30363D;
    }
    .stTabs [aria-selected="true"] {
        background-color: #D32F2F !important;
        color: white !important;
        border: none;
    }

    /* BOUTONS PERSONNALISÉS */
    .stButton > button {
        background-color: #D32F2F;
        color: white;
        border: none;
        border-radius: 5px;
        font-weight: 600;
        transition: 0.3s;
    }
    .stButton > button:hover {
        background-color: #B71C1C;
        color: white;
        border: 1px solid white;
    }

    /* ALTES (SUCCESS/ERROR/WARNING) AVEC FOND SOMBRE */
    .stAlert {
        background-color: #161B22;
        border: 1px solid #30363D;
        color: white;
    }
    
    /* COULEUR DES RADIO BUTTONS */
    div[role="radiogroup"] label {
        color: white !important;
    }
</style>

<div class="heart-rate">
    <div class="heart-line"></div>
    <div class="fade-in"></div>
</div>
""", unsafe_allow_html=True)

# --- FONCTIONS UTILITAIRES (CACHÉES) ---
@st.cache_resource
def load_model():
    """Charge le modèle et les métadonnées depuis le fichier .pkl"""
    try:
        data = joblib.load('nb_streamlit_model.pkl')
        return data
    except FileNotFoundError:
        st.error("🚨 ERREUR CRITIQUE : Le fichier 'nb_streamlit_model.pkl' est introuvable.")
        return None

@st.cache_data
def load_data():
    """Charge les données brutes pour l'analyse"""
    try:
        df = pd.read_csv('attaque_cardiaque.csv')
        return df
    except FileNotFoundError:
        st.error("🚨 ERREUR CRITIQUE : Le fichier 'attaque_cardiaque.csv' est introuvable.")
        return None

# --- SIDEBAR (NAVIGATION) ---
st.sidebar.image("https://img.icons8.com/color/144/000000/heart-with-pulse.png", width=120)
st.sidebar.markdown("<h2 style='text-align: center; color: #FF5252;'>MED-PREDICT</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

pages = ["🏠 Le Projet", "📊 Analyse des Données", "⚙️ Performance Modèle", "🔮 Simulateur & Prédiction"]
selection = st.sidebar.radio("Navigation :", pages)

st.sidebar.markdown("---")
st.sidebar.markdown("### 👨‍💻 Auteur")
st.sidebar.info(
    "**MALOO BELL Loïck Michel**\n\n"
    "Ingénieur MSI\n"
    "Saint Jean Ingénieur\n"
    "Cameroun, Yaoundé"
)

# --- CHARGEMENT DES RESSOURCES ---
model_data = load_model()
df = load_data()

if model_data is None or df is None:
    st.stop() # Arrête l'app si les fichiers manquent

model = model_data['model']
metadata = model_data['metadata']

# --- PAGE 1 : LE PROJET (HOME) ---
if selection == "🏠 Le Projet":
    st.title("❤️ Prédiction de Survie - Insuffisance Cardiaque")
    
    st.markdown("""
    <div style='background-color: #161B22; padding: 20px; border-radius: 10px; border-left: 5px solid #D32F2F;'>
        <h3 style='margin-top:0'>Contexte Clinique</h3>
        <p>L'insuffisance cardiaque est un événement clinique majeur. Ce projet vise à développer une solution 
        <b>d'Intelligence Artificielle</b> capable d'estimer la probabilité de décès d'un patient en fonction de ses indicateurs cliniques.</p>
        <p>Cette application permet aux médecins d'avoir une <b>aide à la décision</b> rapide et fiable.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.write("") # Spacer
    
    st.subheader("🎯 Objectifs & Technologie")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        * **Analyser** les facteurs de risques cliniques.
        * **Prédire** l'issue (Survivant / Décédé).
        * **Déployer** une solution utilisable en temps réel.
        """)
    with col2:
        st.markdown("""
        * **Algorithme :** Naive Bayes (Optimisé)
        * **Stack :** Python, Scikit-learn, Streamlit, Plotly
        * **Design :** Interface Médicale Haute Visibilité
        """)
    
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Clients analysés", "5000", delta_color="off")
    col2.metric("Variables cliniques", "12", delta_color="off")
    col3.metric("Précision Modèle", f"{metadata['accuracy_test']:.2%}", delta="Optimisé")

# --- PAGE 2 : ANALYSE DES DONNÉES (EDA) ---
elif selection == "📊 Analyse des Données":
    st.title("📊 Exploration des Données (EDA)")
    
    tab_labels = [
        "Nettoyage & Qualité",
        "Distributions",
        "Corrélations"
    ]
    tab1, tab2, tab3 = st.tabs(tab_labels)

    with tab1:
        st.header("Rigueur et Nettoyage des Données")
        st.markdown("""
        <div style='padding: 15px; border: 1px solid #D32F2F; border-radius: 5px; background-color: rgba(211, 47, 47, 0.1);'>
            ⚠️ <b>Remarque critique sur la variable 'time' :</b><br>
            La variable <code>time</code> a été <b>supprimée</b>. Elle représente la durée de suivi jusqu'au décès, ce qui constitue une 
            fuite de données (data leakage). Son utilisation fausserait le diagnostic prédictif.
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")

        # Graphique Qualité Données
        nb_init = df.shape[0]
        nb_clean = df.drop_duplicates().shape[0]

        fig_clean = go.Figure(data=[
            go.Bar(name='Données Brutes', x=['Volume'], y=[nb_init], marker_color='#EF5350'), # Rouge clair
            go.Bar(name='Après Nettoyage', x=['Volume'], y=[nb_clean], marker_color='#66BB6A') # Vert
        ])
        fig_clean.update_layout(
            title="Suppression des doublons (Data Quality)",
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_clean, use_container_width=True)

    with tab2:
        st.header("Distribution des Variables Cliniques")
        # Mapping pour affichage lisible des variables catégorielles
        df_viz = df.copy()
        mapping_dict = {
            'sex': {1: 'Homme', 0: 'Femme'},
            'smoking': {1: 'Fumeur', 0: 'Non-Fumeur'},
            'diabetes': {1: 'Diabétique', 0: 'Sain'},
            'anaemia': {1: 'Anémie', 0: 'Normal'},
            'high_blood_pressure': {1: 'Hypertension', 0: 'Normal'},
            'DEATH_EVENT': {1: 'Décédé', 0: 'Survivant'}
        }
        for col, mapping in mapping_dict.items():
            if col in df_viz.columns:
                df_viz[col] = df_viz[col].map(mapping)

        var_viz = st.selectbox("Choisir une variable à visualiser :", df_viz.columns)

        if df_viz[var_viz].nunique() < 10:  # Catégorielle
            fig = px.pie(df_viz, names=var_viz, title=f"Répartition : {var_viz}",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
        else:  # Numérique
            color_col = "DEATH_EVENT" if "DEATH_EVENT" in df_viz.columns else None
            fig = px.histogram(
                df_viz, x=var_viz, color=color_col, nbins=30,
                title=f"Distribution de {var_viz} selon le décès" if color_col else f"Distribution de {var_viz}",
                marginal="box", barmode="overlay",
                color_discrete_map={"Survivant": '#66BB6A', "Décédé": '#EF5350'} if color_col else None
            )

        fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.header("Analyse des Corrélations")
        
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", 
                             color_continuous_scale="RdBu_r", 
                             title="Matrice de Corrélation")
        fig_corr.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_corr, use_container_width=True)

# --- PAGE 3 : PERFORMANCE ---
elif selection == "⚙️ Performance Modèle":
    st.title("⚙️ Performance : Standard vs Optimisé")
    
    # 1. MESSAGE EXPLICATIF (CRITIQUE EN MÉDECINE)
    st.markdown("""
    <div style='background-color: #161B22; padding: 20px; border-left: 5px solid #FFD700; border-radius: 5px; margin-bottom: 25px;'>
        <h3 style='color: #FFD700; margin-top:0;'>Optimisation est vitale ?</h3>
        <p style='font-size: 1.1em; line-height: 1.6;'>
            En médecine, toutes les erreurs ne se valent pas.
            <br>
             <b>L'erreur fatale (Faux Négatif) :</b> Prédire qu'un patient va <b>survivre</b> alors qu'il va <b>décéder</b>. Le patient rentre chez lui sans soins et meurt.
            <br>
             <b>Le moindre mal (Faux Positif) :</b> Prédire un décès alors que le patient survit. Le patient est surveillé de près "par précaution".
            <br><br>
            <b>Notre objectif :</b> Nous avons volontairement abaissé le seuil de décision pour <b>capturer un maximum de cas à risque</b>, quitte à avoir quelques fausses alertes. Mieux vaut prévenir que guérir.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 2. PRÉPARATION DES DONNÉES DE TEST
    # On refait le split pour être sûr d'avoir les données de test
    from sklearn.model_selection import train_test_split
    df_clean = df.drop_duplicates()
    X = df_clean.drop(columns=['DEATH_EVENT', 'time']) # 'time' supprimé comme en EDA
    y = df_clean['DEATH_EVENT']
    
    # Random state 42 pour la cohérence avec le notebook
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. CALCULS COMPARATIFS
    # Probabilités brutes
    y_probs = model.predict_proba(X_test)[:, 1]
    
    # A. Scénario Standard (Seuil 0.5 par défaut)
    threshold_std = 0.5
    y_pred_std = (y_probs >= threshold_std).astype(int)
    cm_std = confusion_matrix(y_test, y_pred_std)
    fn_std = cm_std[1][0] # Faux Négatifs Standard
    
    # B. Scénario Optimisé (Ton modèle wrapper)
    y_pred_opt = model.predict(X_test) # Utilise ton seuil magique encapsulé
    threshold_opt = model.threshold # On récupère la valeur du seuil pour l'affichage
    cm_opt = confusion_matrix(y_test, y_pred_opt)
    fn_opt = cm_opt[1][0] # Faux Négatifs Optimisés

    # 4. AFFICHAGE CÔTE À CÔTE
    col1, col2 = st.columns(2)
    
    # --- COLONNE GAUCHE : STANDARD ---
    with col1:
        st.subheader(f"1️⃣ Modèle Standard (Seuil {threshold_std})")
        st.write("Vision classique (Précision globale)")
        
        fig_std = px.imshow(cm_std, text_auto=True, 
                           labels=dict(x="Prédiction", y="Réalité", color="Nombre"),
                           x=['Survivant', 'Décédé'], y=['Survivant', 'Décédé'],
                           color_continuous_scale='Greys')
        fig_std.update_layout(title="Matrice de Confusion Standard", template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_std, use_container_width=True)
        
        st.error(f"☠️ Décès manqués (Faux Négatifs) : {fn_std}")

    # --- COLONNE DROITE : OPTIMISÉ ---
    with col2:
        st.subheader(f"2️⃣ Modèle Optimisé (Seuil {threshold_opt:.3f})")
        st.write("Vision Médicale (Sécurité Patient)")
        
        fig_opt = px.imshow(cm_opt, text_auto=True, 
                           labels=dict(x="Prédiction", y="Réalité", color="Nombre"),
                           x=['Survivant', 'Décédé'], y=['Survivant', 'Décédé'],
                           color_continuous_scale='Reds')
        fig_opt.update_layout(title="Matrice de Confusion Optimisée", template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_opt, use_container_width=True)
        
        # Calcul de l'amélioration
        diff_fn = fn_std - fn_opt
        if diff_fn > 0:
            st.success(f"❤️ Vies potentiellement sauvées par l'IA : +{diff_fn} (par rapport au standard)")
            st.caption(f"Le nombre de décès manqués est passé de {fn_std} à {fn_opt}.")
        else:
            st.info(f"Faux Négatifs : {fn_opt}")

    st.markdown("---")
    
    # 5. COURBE ROC (Toujours utile pour les experts)
    st.subheader("Performance Globale (Courbe ROC)")
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    fig_roc = px.area(
        x=fpr, y=tpr,
        title=f'Zone sous la courbe (AUC = {metadata["auc_test"]:.3f})',
        labels=dict(x='Taux Faux Positifs', y='Taux Vrais Positifs'),
    )
    fig_roc.add_shape(type='line', line=dict(dash='dash', color='white'), x0=0, x1=1, y0=0, y1=1)
    
    # Ajout du point de fonctionnement actuel
    # On calcule le TPR et FPR pour ton seuil optimisé
    tn, fp, fn, tp = cm_opt.ravel()
    tpr_opt = tp / (tp + fn)
    fpr_opt = fp / (fp + tn)
    
    fig_roc.add_trace(go.Scatter(x=[fpr_opt], y=[tpr_opt], mode='markers', 
                                 marker=dict(color='yellow', size=15, symbol='star'),
                                 name=f"Ton Seuil ({threshold_opt:.2f})"))
    
    fig_roc.update_traces(line_color='#FF5252', selector=dict(type='area')) 
    fig_roc.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_roc, use_container_width=True)

# --- PAGE 4 : SIMULATEUR ---
elif selection == "🔮 Simulateur & Prédiction":
    st.title("🔮 Simulateur de Risque Médical")
    
    st.markdown("""
    <style>
    .stRadio > label {font-size: 1.2rem; font-weight: bold; color: #FF5252;}
    </style>
    """, unsafe_allow_html=True)
    
    type_pred = st.radio("Mode d'utilisation : Étude faites sur des patients de 40-90 ans", ["Simulation Manuelle (Patient Unique)", "Chargement de Fichier (Analyse en masse)"])
    
    if type_pred == "Simulation Manuelle (Patient Unique)":
        st.info("Remplissez les paramètres cliniques ci-dessous.")
        
        with st.form("simul_form"):
            st.markdown("#### 📝 Dossier Patient")
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Âge", min_value=40, max_value=90, value=60)
                anaemia = st.selectbox("Anémie", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
                creatinine = st.number_input("Créatinine CPK", value=582)
                diabetes = st.selectbox("Diabète", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
            
            with c2:
                ejection = st.number_input("Fraction d'éjection (%)", value=38)
                hbp = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
                platelets = st.number_input("Plaquettes (kilo-)", value=263358.0)
                serum_creat = st.number_input("Sérum Créatinine", value=1.1)
                
            with c3:
                serum_sodium = st.number_input("Sérum Sodium", value=137)
                sex = st.selectbox("Sexe", [1, 0], format_func=lambda x: "Homme" if x==1 else "Femme")
                smoking = st.selectbox("Fumeur", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
            
            submit = st.form_submit_button("LANCER LE DIAGNOSTIC IA ⚡")
        
        if submit:
            input_data = pd.DataFrame({
                'age': [age], 'anaemia': [anaemia], 'creatinine_phosphokinase': [creatinine],
                'diabetes': [diabetes], 'ejection_fraction': [ejection], 'high_blood_pressure': [hbp],
                'platelets': [platelets], 'serum_creatinine': [serum_creat], 'serum_sodium': [serum_sodium],
                'sex': [sex], 'smoking': [smoking]
            })
            
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]
            prob_death = proba[1]
            
            st.markdown("---")
            st.subheader("Résultat de l'analyse :")
            
            col_res1, col_res2 = st.columns([1, 2])
            
            with col_res1:
                if prediction == 1:
                    st.markdown("""
                    <div style='background-color: #B71C1C; padding: 20px; border-radius: 10px; text-align: center;'>
                        <h1 style='color: white; margin:0;'>⚠️</h1>
                        <h3 style='color: white; margin:0;'>RISQUE ÉLEVÉ</h3>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style='background-color: #1B5E20; padding: 20px; border-radius: 10px; text-align: center;'>
                        <h1 style='color: white; margin:0;'>✅</h1>
                        <h3 style='color: white; margin:0;'>PATIENT STABLE</h3>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col_res2:
                st.write(f"Probabilité estimée de décès : **{prob_death:.1%}**")
                # Custom Progress Bar via HTML car celle de Streamlit est difficile à styliser parfaitement
                color_bar = "red" if prob_death > 0.5 else "#66BB6A"
                st.markdown(f"""
                <div style="width: 100%; background-color: #30363D; border-radius: 5px;">
                    <div style="width: {prob_death*100}%; height: 24px; background-color: {color_bar}; border-radius: 5px; text-align: center; color: white; font-weight: bold;">
                    {prob_death*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if prob_death > 0.5:
                    st.warning("Indicateurs critiques détectés. Surveillance immédiate requise.")
                else:
                    st.success("Indicateurs rassurants selon le modèle statistique.")

    else: # Mode Fichier CSV
        st.subheader("Analyse en masse (Batch Processing)")
        uploaded_file = st.file_uploader("Téléchargez un fichier CSV de patients", type=["csv"])
        
        if uploaded_file is not None:
            input_df = pd.read_csv(uploaded_file)
            st.dataframe(input_df.head())
            
            if st.button("Lancer les prédictions par lot"):
                required_cols = ['age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 'ejection_fraction', 
                                 'high_blood_pressure', 'platelets', 'serum_creatinine', 'serum_sodium', 'sex', 'smoking']
                try:
                    X_batch = input_df[required_cols]
                    preds = model.predict(X_batch)
                    probas = model.predict_proba(X_batch)[:, 1]
                    
                    input_df['Prédiction_Décès'] = preds
                    input_df['Probabilité_Décès'] = probas
                    input_df['Résultat'] = input_df['Prédiction_Décès'].map({1: 'Décès', 0: 'Survie'})
                    
                    st.success("✅ Analyse terminée !")
                    st.dataframe(input_df)
                    
                    csv = input_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Télécharger les résultats", data=csv,
                        file_name="resultats_analyse_ia.csv", mime="text/csv",
                    )
                    
                except KeyError as e:
                    st.error(f"Erreur colonnes manquantes : {e}")

# --- PIED DE PAGE ---
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #8b949e;'>© 2025 - Application développée par MALOO BELL Loïck Michel - Saint Jean Ingénieur</p>", 
    unsafe_allow_html=True
)