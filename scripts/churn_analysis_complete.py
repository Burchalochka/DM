
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import xgboost as xgb
from scipy import stats

# Налаштування візуалізації
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)

# ============================================================================
# ГОЛОВНА ФУНКЦІЯ
# ============================================================================

def run_complete_churn_analysis(filepath):
    """
    Основна функція для виконання повного аналізу churn
    
    Args:
        filepath: шлях до CSV файлу з даними
        
    Returns:
        dict з результатами аналізу
    """
    print("="*80)
    print("🚀 CHURN ANALYSIS - AI ASSISTANT APP")
    print("="*80)
    
    # КРОК 1: Завантаження даних
    df = load_data(filepath)
    
    # КРОК 2: Feature Engineering
    df = extract_event_properties(df)
    onb_metrics = create_onboarding_metrics(df)
    eng_metrics = create_engagement_metrics(df)
    
    # КРОК 3: Об'єднання метрик
    user_data = create_user_dataset(df, onb_metrics, eng_metrics)
    
    # КРОК 4: Статистичний аналіз
    significant_features = perform_statistical_tests(user_data)
    
    # КРОК 5: Візуалізація
    create_all_visualizations(user_data)
    
    # КРОК 6: ML Models
    models, predictions = train_and_compare_models(user_data)
    
    # КРОК 7: Класифікація NA користувачів
    na_predictions = classify_na_users(user_data, models['best_model'])
    
    # КРОК 8: Рекомендації
    recommendations = generate_recommendations(user_data, significant_features)
    
    # Збереження рекомендацій
    save_recommendations(recommendations)
    
    print("\n" + "="*80)
    print("✅ АНАЛІЗ ЗАВЕРШЕНО!")
    print("="*80)
    
    return {
        'user_data': user_data,
        'models': models,
        'na_predictions': na_predictions,
        'recommendations': recommendations
    }

# ============================================================================
# ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ
# ============================================================================

def load_data(filepath):
    """Завантажує та конвертує дати"""
    print("\n📂 [1/8] Завантаження даних...")
    df = pd.read_csv(filepath)
    
    df['install_date'] = pd.to_datetime(df['install_date'])
    df['event_date'] = pd.to_datetime(df['event_date'])
    df['install_time'] = pd.to_datetime(df['install_time'], format='%H:%M:%S', errors='coerce')
    df['event_time'] = pd.to_datetime(df['event_time'], format='%H:%M:%S', errors='coerce')
    
    print(f"   ✓ {len(df):,} подій від {df['user_id'].nunique():,} користувачів")
    print(f"   ✓ Churn: {dict(df.groupby('user_id')['is_churned'].first().value_counts())}")
    
    return df

def extract_event_properties(df):
    """Витягує властивості з event_properties"""
    print("\n🔍 [2/8] Витягування властивостей подій...")
    
    df['screen_name'] = df['event_properties'].str.extract(r'"screen_name":"([^"]+)"')
    df['model_type'] = df['event_properties'].str.extract(r'"model_type":"([^"]+)"')
    df['answers'] = df['event_properties'].str.extract(r'"answers":"([^"]+)"')
    
    return df

# ============================================================================
# МЕТРИКИ ОНБОРДИНГУ
# ============================================================================

def create_onboarding_metrics(df):
    """Розраховує метрики онбордингу для кожного користувача"""
    print("\n📊 [3/8] Розрахунок метрик онбордингу...")
    
    onb_events = df[df['event_type'].str.contains('onboarding|quiz|subscription', na=False)]
    
    metrics_list = []
    for user_id in df['user_id'].unique():
        user_onb = onb_events[onb_events['user_id'] == user_id].sort_values(['event_date', 'event_time'])
        
        if len(user_onb) == 0:
            metrics_list.append({
                'user_id': user_id,
                'onboarding_duration_sec': 0,
                'skip_rate': 0,
                'total_screens': 0,
                'has_subscription': False,
                'user_goal': 'unknown'
            })
            continue
        
        # Тривалість
        duration = 0
        if len(user_onb) > 1:
            first_ts = user_onb.iloc[0]['event_date']
            last_ts = user_onb.iloc[-1]['event_date']
            duration = (last_ts - first_ts).total_seconds()
        
        # Скіпи
        screens = user_onb[user_onb['event_type'].str.contains('screen_view', na=False)].shape[0]
        skips = user_onb[user_onb['event_type'].str.contains('skip', na=False)].shape[0]
        skip_rate = skips / screens if screens > 0 else 0
        
        # Підписка
        has_sub = (user_onb['event_type'] == 'sale_confirmation_success').any()
        
        # Відповіді на квіз
        quiz_ans = user_onb[user_onb['answers'].notna()]['answers'].values
        goal = ' '.join(quiz_ans) if len(quiz_ans) > 0 else 'unknown'
        
        metrics_list.append({
            'user_id': user_id,
            'onboarding_duration_sec': duration,
            'skip_rate': skip_rate,
            'total_screens': screens,
            'has_subscription': has_sub,
            'user_goal': goal
        })
    
    print(f"   ✓ Метрики для {len(metrics_list):,} користувачів")
    return pd.DataFrame(metrics_list)

# ============================================================================
# МЕТРИКИ ENGAGEMENT
# ============================================================================

def create_engagement_metrics(df):
    """Розраховує метрики взаємодії з додатком"""
    print("\n💬 [4/8] Розрахунок метрик engagement...")
    
    engage_events = ['main_screen_view', 'chat_screen_view', 'open_chat_tap',
                     'send_message_tap', 'answer_received', 'answer_like_tap',
                     'answer_dislike_tap', 'history_tap', 'advanced_model_tap']
    
    eng_df = df[df['event_type'].isin(engage_events)]
    
    metrics_list = []
    for user_id in df['user_id'].unique():
        user_all = df[df['user_id'] == user_id]
        user_eng = eng_df[eng_df['user_id'] == user_id]
        
        install_dt = user_all['install_date'].min()
        last_dt = user_all['event_date'].max()
        
        # Події в перші 24 год
        first_24h = install_dt + timedelta(hours=24)
        events_24h = user_eng[user_eng['event_date'] <= first_24h].shape[0]
        
        # Загальні метрики
        total_events = user_eng.shape[0]
        active_days = user_eng['event_date'].nunique()
        recency = (pd.Timestamp.now() - last_dt).days
        lifetime = (last_dt - install_dt).days + 1
        
        # Чати та повідомлення
        chats = user_eng[user_eng['event_type'] == 'open_chat_tap'].shape[0]
        messages = user_eng[user_eng['event_type'] == 'send_message_tap'].shape[0]
        answers = user_eng[user_eng['event_type'] == 'answer_received'].shape[0]
        errors = user_eng[user_eng['event_type'] == 'answer_error'].shape[0]
        likes = user_eng[user_eng['event_type'] == 'answer_like_tap'].shape[0]
        dislikes = user_eng[user_eng['event_type'] == 'answer_dislike_tap'].shape[0]
        
        # Стиль
        if messages > 10:
            style = 'active'
        elif messages > 3:
            style = 'moderate'
        elif messages > 0:
            style = 'light'
        else:
            style = 'observer'
        
        metrics_list.append({
            'user_id': user_id,
            'events_24h': events_24h,
            'total_events': total_events,
            'active_days': active_days,
            'recency_days': recency,
            'lifetime_days': lifetime,
            'chats': chats,
            'messages': messages,
            'answers': answers,
            'errors': errors,
            'likes': likes,
            'dislikes': dislikes,
            'style': style
        })
    
    print(f"   ✓ Метрики для {len(metrics_list):,} користувачів")
    return pd.DataFrame(metrics_list)

# ============================================================================
# ОБ'ЄДНАННЯ ТА ПІДГОТОВКА ДАТАСЕТУ
# ============================================================================

def create_user_dataset(df, onb_metrics, eng_metrics):
    """Об'єднує всі метрики в один датасет користувачів"""
    print("\n🔗 [5/8] Створення фінального датасету...")
    
    # Отримуємо is_churned для кожного користувача
    churn_status = df.groupby('user_id')['is_churned'].first().reset_index()
    
    # Об'єднуємо
    user_data = eng_metrics.merge(onb_metrics, on='user_id', how='left')
    user_data = user_data.merge(churn_status, on='user_id', how='left')
    
    # Категорізуємо цілі
    user_data['goal_category'] = user_data['user_goal'].apply(categorize_goal)
    
    # Заповнюємо пропущені
    numeric_cols = ['onboarding_duration_sec', 'skip_rate', 'events_24h', 
                   'total_events', 'active_days', 'messages', 'chats']
    for col in numeric_cols:
        if col in user_data.columns:
            user_data[col] = user_data[col].fillna(0)
    
    print(f"   ✓ Фінальний датасет: {len(user_data):,} користувачів")
    print(f"   ✓ Користувачів з NA: {user_data['is_churned'].isna().sum()}")
    
    return user_data

def categorize_goal(goal_text):
    """Категоризує цілі користувачів"""
    if pd.isna(goal_text) or goal_text == '':
        return 'unknown'
    
    goal_lower = str(goal_text).lower()
    cats = []
    
    if any(w in goal_lower for w in ['code', 'coding', 'programming']):
        cats.append('coding-assistance')
    if any(w in goal_lower for w in ['business', 'work', 'professional']):
        cats.append('business-purposes')
    if any(w in goal_lower for w in ['content', 'writing', 'creative']):
        cats.append('content-creation')
    if any(w in goal_lower for w in ['learn', 'education', 'study']):
        cats.append('education')
    if any(w in goal_lower for w in ['essay', 'paper', 'article']):
        cats.append('essay-writing')
    if any(w in goal_lower for w in ['fun', 'entertainment']):
        cats.append('entertainment')
    if any(w in goal_lower for w in ['social', 'media', 'post']):
        cats.append('social-media')
    if any(w in goal_lower for w in ['health', 'mental', 'wellness']):
        cats.append('mental-health')
    
    return ' '.join(cats) if cats else 'unknown'

# ============================================================================
# СТАТИСТИЧНИЙ АНАЛІЗ
# ============================================================================

def perform_statistical_tests(user_data):
    """Виконує t-тести для знаходження значущих факторів"""
    print("\n📈 [6/8] Статистичний аналіз (t-tests)...")
    
    churned = user_data[user_data['is_churned'] == 1.0]
    retained = user_data[user_data['is_churned'] == 0.0]
    
    print(f"\n   Вибірки: Churned={len(churned)}, Retained={len(retained)}")
    
    test_cols = ['events_24h', 'onboarding_duration_sec', 'skip_rate', 
                 'active_days', 'messages', 'chats', 'errors', 'likes']
    
    print(f"\n   {'Метрика':<25} {'Churned':<12} {'Retained':<12} {'P-value':<10} {'Знач.'}")
    print("   " + "-"*70)
    
    significant = []
    for col in test_cols:
        if col not in user_data.columns:
            continue
            
        ch_vals = churned[col].dropna()
        ret_vals = retained[col].dropna()
        
        if len(ch_vals) > 0 and len(ret_vals) > 0:
            t_stat, p_val = stats.ttest_ind(ch_vals, ret_vals)
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            
            print(f"   {col:<25} {ch_vals.mean():<12.2f} {ret_vals.mean():<12.2f} {p_val:<10.4f} {sig}")
            
            if p_val < 0.05:
                significant.append(col)
    
    print(f"\n   ✓ Значущих факторів: {len(significant)}")
    return significant
# ============================================================================
# ВІЗУАЛІЗАЦІЯ
# ============================================================================

def create_all_visualizations(user_data):
    """Створює всі візуалізації"""
    print("\n📊 [7/8] Створення візуалізацій...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Churn Analysis Dashboard', fontsize=16, y=1.00)
    
    churned = user_data[user_data['is_churned'] == 1.0]
    retained = user_data[user_data['is_churned'] == 0.0]
    
    # 1. Churn by Goal
    ax1 = axes[0, 0]
    goal_churn = user_data.groupby('goal_category').agg({
        'is_churned': 'mean',
        'user_id': 'count'
    }).rename(columns={'user_id': 'count'})
    goal_churn = goal_churn[goal_churn['count'] >= 50].sort_values('is_churned', ascending=False).head(12)
    goal_churn['is_churned'].plot(kind='barh', ax=ax1, color='coral')
    ax1.set_title('Churn Rate by Goal Category')
    ax1.set_xlabel('Churn Rate')
    
    # 2. Engagement 24h
    ax2 = axes[0, 1]
    ax2.hist(churned['events_24h'], bins=30, alpha=0.6, label='Churned', color='red', density=True)
    ax2.hist(retained['events_24h'], bins=30, alpha=0.6, label='Retained', color='green', density=True)
    ax2.set_title('Interaction Intensity (First 24h)')
    ax2.set_xlabel('Events')
    ax2.legend()
    
    # 3. Skip Rate
    ax3 = axes[0, 2]
    skip_bins = pd.cut(user_data['skip_rate'], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    skip_churn = user_data.groupby(skip_bins)['is_churned'].mean()
    skip_churn.plot(kind='bar', ax=ax3, color='orange')
    ax3.set_title('Churn Rate by Skip Rate')
    ax3.set_ylabel('Churn Rate')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Messages
    ax4 = axes[1, 0]
    ax4.hist(churned['messages'], bins=20, alpha=0.6, label='Churned', color='red', density=True)
    ax4.hist(retained['messages'], bins=20, alpha=0.6, label='Retained', color='green', density=True)
    ax4.set_title('Messages Sent Distribution')
    ax4.set_xlabel('Messages')
    ax4.legend()
    
    # 5. Engagement Style
    ax5 = axes[1, 1]
    style_churn = user_data.groupby('style')['is_churned'].mean().sort_values(ascending=False)
    style_churn.plot(kind='bar', ax=ax5, color='steelblue')
    ax5.set_title('Churn Rate by Engagement Style')
    ax5.set_ylabel('Churn Rate')
    ax5.tick_params(axis='x', rotation=45)
    
    # 6. Onboarding Duration
    ax6 = axes[1, 2]
    duration_bins = pd.qcut(user_data['onboarding_duration_sec'], q=5, duplicates='drop')
    dur_churn = user_data.groupby(duration_bins)['is_churned'].mean()
    dur_churn.plot(kind='bar', ax=ax6, color='purple')
    ax6.set_title('Churn Rate by Onboarding Duration')
    ax6.set_ylabel('Churn Rate')
    ax6.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('churn_visualizations.png', dpi=300, bbox_inches='tight')
    print("   ✓ Збережено: churn_visualizations.png")

# ============================================================================
# MACHINE LEARNING
# ============================================================================

def train_and_compare_models(user_data):
    """Навчає та порівнює моделі ML"""
    print("\n🤖 [8/8] Навчання ML моделей...")
    
    # Підготовка даних
    known_data = user_data[user_data['is_churned'].notna()].copy()
    
    # Features
    feature_cols = ['events_24h', 'onboarding_duration_sec', 'skip_rate',
                   'active_days', 'messages', 'chats', 'errors', 'likes',
                   'dislikes', 'total_events', 'has_subscription']
    
    # Encode categoricals
    le_goal = LabelEncoder()
    le_style = LabelEncoder()
    known_data['goal_encoded'] = le_goal.fit_transform(known_data['goal_category'].fillna('unknown'))
    known_data['style_encoded'] = le_style.fit_transform(known_data['style'].fillna('observer'))
    feature_cols += ['goal_encoded', 'style_encoded']
    
    X = known_data[feature_cols].fillna(0)
    y = known_data['is_churned']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    models_results = {}
    
    # Logistic Regression
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    lr.fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)
    y_proba_lr = lr.predict_proba(X_test_sc)[:, 1]
    
    models_results['Logistic Regression'] = {
        'model': lr,
        'scaler': scaler,
        'accuracy': (y_pred_lr == y_test).mean(),
        'roc_auc': roc_auc_score(y_test, y_proba_lr),
        'f1': f1_score(y_test, y_pred_lr)
    }
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, class_weight='balanced')
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]
    
    models_results['Random Forest'] = {
        'model': rf,
        'scaler': None,
        'accuracy': (y_pred_rf == y_test).mean(),
        'roc_auc': roc_auc_score(y_test, y_proba_rf),
        'f1': f1_score(y_test, y_pred_rf)
    }
    
    # XGBoost
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, scale_pos_weight=scale_pos)
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
    
    models_results['XGBoost'] = {
        'model': xgb_model,
        'scaler': None,
        'accuracy': (y_pred_xgb == y_test).mean(),
        'roc_auc': roc_auc_score(y_test, y_proba_xgb),
        'f1': f1_score(y_test, y_pred_xgb)
    }
    
    # Comparison
    print(f"\n   {'Model':<20} {'Accuracy':<12} {'ROC-AUC':<12} {'F1-Score':<12}")
    print("   " + "-"*60)
    for name, res in models_results.items():
        print(f"   {name:<20} {res['accuracy']:<12.3f} {res['roc_auc']:<12.3f} {res['f1']:<12.3f}")
    
    # Best model
    best_name = max(models_results, key=lambda x: models_results[x]['roc_auc'])
    print(f"\n   ✓ Найкраща модель: {best_name}")
    
    # Feature Importance
    if best_name != 'Logistic Regression':
        imp = pd.DataFrame({
            'feature': feature_cols,
            'importance': models_results[best_name]['model'].feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        print(f"\n   Топ-10 важливих features ({best_name}):")
        for _, row in imp.iterrows():
            print(f"      {row['feature']:<30} {row['importance']:.4f}")
    
    return {
        'all_models': models_results,
        'best_model': {'name': best_name, **models_results[best_name]},
        'feature_columns': feature_cols,
        'encoders': {'goal': le_goal, 'style': le_style}
    }, {'X_test': X_test, 'y_test': y_test}

# ============================================================================
# КЛАСИФІКАЦІЯ NA КОРИСТУВАЧІВ
# ============================================================================

def classify_na_users(user_data, best_model_dict):
    """Класифікує користувачів з NA в is_churned"""
    print("\n🔮 Класифікація NA користувачів...")
    
    na_users = user_data[user_data['is_churned'].isna()].copy()
    
    if len(na_users) == 0:
        print("   ℹ️ Немає користувачів з NA")
        return None
    
    print(f"   Користувачів з NA: {len(na_users)}")
    
    # Prepare features
    feature_cols = best_model_dict.get('feature_columns', [])
    
    # Encode categoricals для NA users
    le_goal = best_model_dict['encoders']['goal']
    le_style = best_model_dict['encoders']['style']
    
    na_users['goal_encoded'] = na_users['goal_category'].fillna('unknown').apply(
        lambda x: le_goal.transform([x])[0] if x in le_goal.classes_ else -1
    )
    na_users['style_encoded'] = na_users['style'].fillna('observer').apply(
        lambda x: le_style.transform([x])[0] if x in le_style.classes_ else -1
    )
    
    X_na = na_users[feature_cols].fillna(0)
    
    # Predict
    model = best_model_dict['model']
    scaler = best_model_dict.get('scaler')
    
    if scaler:
        X_na = scaler.transform(X_na)
    
    predictions = model.predict(X_na)
    probabilities = model.predict_proba(X_na)[:, 1]
    
    na_users['predicted_churn'] = predictions
    na_users['churn_probability'] = probabilities
    
    print(f"   ✓ Прогноз: Churned={sum(predictions)}, Retained={len(predictions)-sum(predictions)}")
    print(f"   ✓ Середня ймовірність churn: {probabilities.mean():.3f}")
    
    # Save
    na_users[['user_id', 'predicted_churn', 'churn_probability']].to_csv(
        'na_users_predictions.csv', index=False
    )
    print("   ✓ Збережено: na_users_predictions.csv")
    
    return na_users

# ============================================================================
# РЕКОМЕНДАЦІЇ
# ============================================================================

def generate_recommendations(user_data, significant_features):
    """Генерує рекомендації на основі аналізу"""
    print("\n💡 Генерація рекомендацій...")
    
    churned = user_data[user_data['is_churned'] == 1.0]
    retained = user_data[user_data['is_churned'] == 0.0]
    
    recommendations = []
    
    # 1. Low engagement in first 24h
    if 'events_24h' in significant_features:
        ch_median = churned['events_24h'].median()
        ret_median = retained['events_24h'].median()
        recommendations.append({
            'problem': 'Низька активність в перші 24 години',
            'insight': f'Churned users: {ch_median:.0f} events vs Retained: {ret_median:.0f} events',
            'action': 'Додати onboarding notifications/tooltips для заохочення використання в перший день',
            'priority': 'HIGH'
        })
    
    # 2. High skip rate
    if 'skip_rate' in significant_features:
        high_skip = user_data[user_data['skip_rate'] > 0.5]
        high_skip_churn = high_skip['is_churned'].mean()
        recommendations.append({
            'problem': 'Високий skip rate під час онбордингу',
            'insight': f'Користувачі з skip_rate > 0.5 мають churn rate {high_skip_churn:.1%}',
            'action': 'Скоротити онбординг, зробити його інтерактивнішим, дозволити пропустити всі кроки',
            'priority': 'HIGH'
        })
    
    # 3. Low messages
    if 'messages' in significant_features:
        ch_msg = churned['messages'].median()
        ret_msg = retained['messages'].median()
        recommendations.append({
            'problem': 'Користувачі які churn відправляють менше повідомлень',
            'insight': f'Churned: {ch_msg:.0f} messages vs Retained: {ret_msg:.0f} messages',
            'action': 'Промпти/приклади запитів, gamification (досягнення за кількість чатів)',
            'priority': 'MEDIUM'
        })
    
    # 4. Specific goal categories
    goal_churn = user_data.groupby('goal_category')['is_churned'].agg(['mean', 'count'])
    high_churn_goals = goal_churn[(goal_churn['count'] >= 50) & (goal_churn['mean'] > 0.80)]
    
    if len(high_churn_goals) > 0:
        recommendations.append({
            'problem': 'Високий churn для певних категорій цілей',
            'insight': f'Категорії з churn > 80%: {", ".join(high_churn_goals.index[:3])}',
            'action': 'Покращити функціонал для цих категорій, додати специфічні features/templates',
            'priority': 'MEDIUM'
        })
    
    # 5. Errors
    if 'errors' in user_data.columns:
        users_with_errors = user_data[user_data['errors'] > 0]
        if len(users_with_errors) > 0:
            error_churn = users_with_errors['is_churned'].mean()
            recommendations.append({
                'problem': 'Помилки під час використання',
                'insight': f'Користувачі з errors мають churn rate {error_churn:.1%}',
                'action': 'Покращити стабільність API, додати fallback mechanisms, зменшити latency',
                'priority': 'HIGH'
            })
    
    print(f"   ✓ Згенеровано {len(recommendations)} рекомендацій")
    return recommendations

def save_recommendations(recommendations):
    """Зберігає рекомендації у файл"""
    with open('churn_recommendations.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("РЕКОМЕНДАЦІЇ ЩОДО ЗМЕНШЕННЯ CHURN RATE\n")
        f.write("="*80 + "\n\n")
        
        for i, rec in enumerate(recommendations, 1):
            f.write(f"\n{i}. [{rec['priority']}] {rec['problem']}\n")
            f.write(f"   Insight: {rec['insight']}\n")
            f.write(f"   Дія: {rec['action']}\n")
            f.write("-"*80 + "\n")
    
    print("   ✓ Збережено: churn_recommendations.txt")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import sys
    
    # Отримуємо шлях до файлу
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        # Дефолтний шлях (ЗМІНІТЬ НА СВІЙ!)
        filepath = "data/dataframe.csv"
    
    import os
    if not os.path.exists(filepath):
        print(f"\n❌ ПОМИЛКА: Файл не знайдено: {filepath}")
        print("\nВикористання:")
        print("   python churn_analysis_complete.py path/to/your/data.csv")
        print("\nАбо змініть дефолтний шлях у коді (рядок 'filepath = ...')")
        sys.exit(1)
    
    # Запуск аналізу
    results = run_complete_churn_analysis(filepath)
    
    # Виведення підсумку
    print("\n" + "="*80)
    print("📊 ПІДСУМОК РЕЗУЛЬТАТІВ")
    print("="*80)
    
    user_data = results['user_data']
    models = results['models']
    
    print(f"\n✅ Загальна кількість користувачів: {len(user_data):,}")
    print(f"✅ Churned: {(user_data['is_churned'] == 1.0).sum():,}")
    print(f"✅ Retained: {(user_data['is_churned'] == 0.0).sum():,}")
    print(f"✅ NA: {user_data['is_churned'].isna().sum():,}")
    
    print(f"\n🤖 Найкраща модель: {models['best_model']['name']}")
    print(f"   ROC-AUC: {models['best_model']['roc_auc']:.3f}")
    print(f"   F1-Score: {models['best_model']['f1']:.3f}")
    
    print(f"\n💡 Рекомендацій: {len(results['recommendations'])}")
    
    print("\n📁 Збережені файли:")
    print("   ✓ churn_visualizations.png")
    print("   ✓ na_users_predictions.csv")
    print("   ✓ churn_recommendations.txt")
    
    print("\n" + "="*80)
    print("✅ ГОТОВО! Успіхів на хакатоні! 🚀")
    print("="*80 + "\n")