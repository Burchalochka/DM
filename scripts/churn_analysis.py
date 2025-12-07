import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import sys
import os
from scipy import stats

# Для ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import xgboost as xgb

# Ігнорування попереджень
warnings.filterwarnings('ignore')

# Налаштування візуалізації
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)

# ============================================================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ============================================================================

def categorize_goal(goal_text):
    """Категоризує цілі користувачів на основі відповідей квізу"""
    if pd.isna(goal_text) or goal_text == '':
        return 'unknown'
    
    goal_lower = str(goal_text).lower()
    cats = []
    
    # Використовуємо існуючі категорії, щоб зберегти консистентність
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
    if any(w in goal_lower for w in ['cook', 'baking']):
        cats.append('cooking')
    
    return ' '.join(cats) if cats else 'unknown'


def save_recommendations(recommendations):
    """Зберігає рекомендації у файл"""
    with open('churn_recommendations.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("💡 РЕКОМЕНДАЦІЇ ЩОДО ЗМЕНШЕННЯ CHURN RATE\n")
        f.write("="*80 + "\n\n")
        
        for i, rec in enumerate(recommendations, 1):
            f.write(f"\n{i}. [{rec['priority']}] {rec['problem']}\n")
            f.write(f"    Insight: {rec['insight']}\n")
            f.write(f"    Дія: {rec['action']}\n")
            f.write("-"*80 + "\n")
    
    print("  ✓ Збережено: churn_recommendations.txt")

# ============================================================================
# КРОКИ АНАЛІЗУ
# ============================================================================

def load_data(filepath):
    """Завантажує та конвертує дати"""
    print("\n📂 [1/8] Завантаження даних...")
    df = pd.read_csv(filepath)
    
    # Конвертація в datetime, ігноруючи час, якщо він не важливий для event_date/install_date
    df['install_date'] = pd.to_datetime(df['install_date'])
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    print(f"  ✓ {len(df):,} подій від {df['user_id'].nunique():,} користувачів")
    # Додано .head() для коректного відображення, якщо NA багато
    churn_counts = df.groupby('user_id')['is_churned'].first().value_counts(dropna=False)
    print(f"  ✓ Churn Statuses:\n{churn_counts.to_string(header=False)}")
    
    return df

def extract_event_properties(df):
    """Витягує властивості з event_properties"""
    print("\n🔍 [2/8] Витягування властивостей подій...")
    
    # Використання .str.extract для вилучення значень
    df['screen_name'] = df['event_properties'].str.extract(r'"screen_name":"([^"]+)"')
    df['model_type'] = df['event_properties'].str.extract(r'"model_type":"([^"]+)"')
    df['answers'] = df['event_properties'].str.extract(r'"answers":"([^"]+)"')
    
    return df

def create_onboarding_metrics(df):
    """Розраховує метрики онбордингу для кожного користувача"""
    print("\n📊 [3/8] Розрахунок метрик онбордингу...")
    
    # Фільтруємо лише події, пов'язані з онбордингом/квізом/підпискою
    onb_events = df[df['event_type'].str.contains('onboarding|quiz|subscription|sale_confirmation', na=False)]
    
    metrics_list = []
    for user_id in df['user_id'].unique():
        user_onb = onb_events[onb_events['user_id'] == user_id].sort_values(['event_date', 'event_counter'])
        
        # Обчислення тривалості
        duration = 0
        if len(user_onb) > 1:
            # Використовуємо найменшу і найбільшу часову мітку для тривалості
            first_ts = user_onb.iloc[0]['event_date']
            last_ts = user_onb.iloc[-1]['event_date']
            # Припускаємо, що event_time в event_date в межах того ж дня, що достатньо для hackathon
            duration = (last_ts - first_ts).total_seconds() 
            
        # Скіпи (пропуски)
        screens = user_onb[user_onb['event_type'].str.contains('screen_view', na=False)].shape[0]
        skips = user_onb[user_onb['event_type'].str.contains('skip_tap', na=False)].shape[0]
        skip_rate = skips / screens if screens > 0 else 0
        
        # Підписка
        has_sub = (user_onb['event_type'] == 'sale_confirmation_success').any()
        
        # Відповіді на квіз
        # Об'єднуємо всі відповіді, щоб категоризувати
        quiz_ans = user_onb[user_onb['answers'].notna()]['answers'].str.replace(':', ',').str.replace(';', ',').values
        goal = ' '.join(quiz_ans) if len(quiz_ans) > 0 else 'unknown'
        
        metrics_list.append({
            'user_id': user_id,
            'onboarding_duration_sec': duration,
            'skip_rate': skip_rate,
            'total_screens': screens,
            'has_subscription': has_sub,
            'user_goal': goal
        })
    
    print(f"  ✓ Метрики для {len(metrics_list):,} користувачів")
    return pd.DataFrame(metrics_list)

def create_engagement_metrics(df):
    """Розраховує метрики взаємодії з додатком"""
    print("\n💬 [4/8] Розрахунок метрик engagement...")
    
    engage_events = ['main_screen_view', 'chat_screen_view', 'open_chat_tap',
                     'send_message_tap', 'answer_received', 'answer_like_tap',
                     'answer_dislike_tap', 'history_tap', 'advanced_model_tap', 'answer_error']
    
    eng_df = df[df['event_type'].isin(engage_events)]
    
    metrics_list = []
    # Групуємо весь DataFrame, щоб уникнути циклу (це швидше)
    user_groups = df.groupby('user_id')
    eng_groups = eng_df.groupby('user_id')
    
    for user_id, user_all in user_groups:
        user_eng = eng_groups.get_group(user_id) if user_id in eng_groups.groups else eng_df.head(0)
        
        install_dt = user_all['install_date'].min()
        last_dt = user_all['event_date'].max()
        
        # Події в перші 24 год
        first_24h = install_dt + timedelta(days=1) # 24 години
        # Рахуємо події, які відбулися після встановлення та до 24h
        events_24h = user_eng[(user_eng['event_date'] >= install_dt) & (user_eng['event_date'] < first_24h)].shape[0]
        
        # Загальні метрики
        total_events = user_eng.shape[0]
        active_days = user_eng['event_date'].nunique()
        # Для хакатону: поточна дата це install_date.max() + 7 днів (приблизний кінець аналізу)
        if last_dt < pd.Timestamp.now().normalize():
             recency = (pd.Timestamp.now().normalize() - last_dt).days
        else: # Якщо останній евент сьогодні, Recency = 0
             recency = 0
        lifetime = (last_dt - install_dt).days + 1
        
        # Чати та повідомлення
        chats = (user_eng['event_type'] == 'open_chat_tap').sum()
        messages = (user_eng['event_type'] == 'send_message_tap').sum()
        answers = (user_eng['event_type'] == 'answer_received').sum()
        errors = (user_eng['event_type'] == 'answer_error').sum()
        likes = (user_eng['event_type'] == 'answer_like_tap').sum()
        dislikes = (user_eng['event_type'] == 'answer_dislike_tap').sum()
        
        # Стиль взаємодії
        if messages >= 10:
            style = 'active'
        elif messages >= 3:
            style = 'moderate'
        elif messages >= 1:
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
    
    print(f"  ✓ Метрики для {len(metrics_list):,} користувачів")
    return pd.DataFrame(metrics_list)

def create_user_dataset(df, onb_metrics, eng_metrics):
    """Об'єднує всі метрики в один датасет користувачів"""
    print("\n🔗 [5/8] Створення фінального датасету...")
    
    # Отримуємо is_churned для кожного користувача
    churn_status = df.groupby('user_id')['is_churned'].first().reset_index()
    
    # Об'єднуємо метрики
    user_data = eng_metrics.merge(onb_metrics, on='user_id', how='left')
    user_data = user_data.merge(churn_status, on='user_id', how='left')
    
    # Категорізуємо цілі
    user_data['goal_category'] = user_data['user_goal'].apply(categorize_goal)
    
    # Заповнюємо пропущені
    # Важливо: recency_days та lifetime_days не мають бути 0 для користувачів, які не взаємодіяли
    # Проте, для інших метрик 0 - це коректне значення, якщо подій не було
    numeric_cols = ['onboarding_duration_sec', 'skip_rate', 'events_24h', 
                    'total_events', 'active_days', 'messages', 'chats', 'errors', 'likes', 'dislikes']
    for col in numeric_cols:
        if col in user_data.columns:
            user_data[col] = user_data[col].fillna(0)
    
    print(f"  ✓ Фінальний датасет: {len(user_data):,} користувачів")
    print(f"  ✓ Користувачів з NA в is_churned (для класифікації): {user_data['is_churned'].isna().sum()}")
    
    return user_data

def perform_statistical_tests(user_data):
    """Виконує t-тести для знаходження значущих факторів між churned та retained"""
    print("\n📈 [6/8] Статистичний аналіз (t-tests)...")
    
    # Фільтруємо лише користувачів з відомим churn-статусом
    known_data = user_data[user_data['is_churned'].notna()]
    churned = known_data[known_data['is_churned'] == 1.0]
    retained = known_data[known_data['is_churned'] == 0.0]
    
    print(f"\n  Вибірки: Churned={len(churned)}, Retained={len(retained)}")
    
    # Метрики для порівняння
    test_cols = ['events_24h', 'onboarding_duration_sec', 'skip_rate', 
                 'active_days', 'messages', 'chats', 'errors', 'likes', 'recency_days']
    
    print(f"\n  {'Метрика':<25} {'Churned (mean)':<18} {'Retained (mean)':<18} {'P-value':<10} {'Знач.'}")
    print("  " + "-"*75)
    
    significant = []
    for col in test_cols:
        if col not in known_data.columns:
            continue
            
        # Застосовуємо логарифмічне перетворення до сильно скошених даних
        if col in ['events_24h', 'messages', 'active_days', 'chats']:
            ch_vals = np.log1p(churned[col].dropna())
            ret_vals = np.log1p(retained[col].dropna())
        else:
            ch_vals = churned[col].dropna()
            ret_vals = retained[col].dropna()
        
        if len(ch_vals) > 5 and len(ret_vals) > 5:
            # t-test для незалежних вибірок
            t_stat, p_val = stats.ttest_ind(ch_vals, ret_vals, equal_var=False) 
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            
            # Виведення середнього для оригінальних даних
            print(f"  {col:<25} {churned[col].mean():<18.2f} {retained[col].mean():<18.2f} {p_val:<10.4f} {sig}")
            
            if p_val < 0.05:
                significant.append(col)
    
    print(f"\n  ✓ Значущих факторів (p < 0.05): {len(significant)}")
    return significant

def create_all_visualizations(user_data):
    """Створює всі візуалізації. Додано  для релевантних графіків."""
    print("\n🖼️ [7/8] Створення візуалізацій...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('User Churn Analysis Dashboard', fontsize=18, y=1.00)
    
    known_data = user_data[user_data['is_churned'].notna()]
    churned = known_data[known_data['is_churned'] == 1.0]
    retained = known_data[known_data['is_churned'] == 0.0]
    
    # 1. Churn by Goal
    ax1 = axes[0, 0]
    goal_churn = known_data.groupby('goal_category').agg(
        is_churned_mean=('is_churned', 'mean'),
        count=('user_id', 'count')
    )
    goal_churn = goal_churn[goal_churn['count'] >= 50].sort_values('is_churned_mean', ascending=False).head(12)
    goal_churn['is_churned_mean'].mul(100).plot(kind='barh', ax=ax1, color=sns.color_palette("rocket", 12))
    ax1.set_title('Churn Rate by Goal Category (Top 12)')
    ax1.set_xlabel('Churn Rate (%)')
    ax1.set_ylabel('Goal Category')
    ax1.grid(axis='x', alpha=0.5)
    #     
    # 2. Engagement 24h Distribution
    ax2 = axes[0, 1]
    sns.kdeplot(churned['events_24h'], ax=ax2, fill=True, alpha=0.6, label='Churned', color='red', bw_adjust=1)
    sns.kdeplot(retained['events_24h'], ax=ax2, fill=True, alpha=0.6, label='Retained', color='green', bw_adjust=1)
    ax2.set_title('Distribution of Interaction Intensity (First 24h)')
    ax2.set_xlabel('Events in First 24h (Log Scale)')
    ax2.set_xscale('log') # Логарифмічна шкала для кращої візуалізації розподілу
    ax2.legend()
    #     
    # 3. Churn Rate by Skip Rate Bins
    ax3 = axes[0, 2]
    # Використовуємо pd.cut для бінів
    skip_bins = pd.cut(known_data['skip_rate'], bins=[-0.01, 0.01, 0.25, 0.5, 0.75, 1.0], labels=['0%', '1-25%', '26-50%', '51-75%', '76-100%'])
    skip_churn = known_data.groupby(skip_bins)['is_churned'].mean().mul(100)
    skip_churn.plot(kind='bar', ax=ax3, color=sns.color_palette("magma", 5))
    ax3.set_title('Churn Rate by Onboarding Skip Rate')
    ax3.set_ylabel('Churn Rate (%)')
    ax3.set_xlabel('Skip Rate Range')
    ax3.tick_params(axis='x', rotation=0)
    #     
    # 4. Messages Sent Distribution
    ax4 = axes[1, 0]
    # Обмеження даних для кращої візуалізації
    max_msg = np.percentile(known_data['messages'], 95)
    sns.histplot(churned[churned['messages'] <= max_msg]['messages'], ax=ax4, bins=20, alpha=0.6, label='Churned', color='red', kde=True)
    sns.histplot(retained[retained['messages'] <= max_msg]['messages'], ax=ax4, bins=20, alpha=0.6, label='Retained', color='green', kde=True)
    ax4.set_title(f'Messages Sent Distribution (Top {max_msg:.0f} messages)')
    ax4.set_xlabel('Messages Sent')
    ax4.legend()
    #     
    # 5. Churn Rate by Engagement Style
    ax5 = axes[1, 1]
    style_churn = known_data.groupby('style')['is_churned'].mean().sort_values(ascending=False).mul(100)
    style_churn.plot(kind='bar', ax=ax5, color=sns.color_palette("viridis", 4))
    ax5.set_title('Churn Rate by Engagement Style')
    ax5.set_ylabel('Churn Rate (%)')
    ax5.set_xlabel('Engagement Style')
    ax5.tick_params(axis='x', rotation=0)
    
    # 6. Churn Rate by Onboarding Duration
    ax6 = axes[1, 2]
    # Фільтруємо лише користувачів, у яких тривалість онбордингу більше 0, щоб уникнути помилки.
    # Ваш статистичний аналіз показав, що медіана = 0, тому розбиття на квантилі всіх даних є проблематичним.
    known_data_nonzero_duration = known_data[known_data['onboarding_duration_sec'] > 0]
    
    if len(known_data_nonzero_duration) > 50: # Перевірка, чи є достатньо даних для візуалізації
        
        # Створюємо 5 рівномірних бінів (квантилів) для ненульової тривалості
        duration_bins = pd.qcut(
            known_data_nonzero_duration['onboarding_duration_sec'], 
            q=5, 
            duplicates='drop',
            # Додаємо мітки для кращої читабельності
            labels=[f'Q{i}' for i in range(1, 6)][:pd.qcut(known_data_nonzero_duration['onboarding_duration_sec'], q=5, duplicates='drop').nunique()]
        )
        
        dur_churn = known_data_nonzero_duration.groupby(duration_bins)['is_churned'].mean().mul(100)
        
        if not dur_churn.empty:
            dur_churn.plot(kind='bar', ax=ax6, color=sns.color_palette("plasma", len(dur_churn)))
            ax6.set_title('Churn Rate by Onboarding Duration (Non-zero)')
            ax6.set_ylabel('Churn Rate (%)')
            ax6.set_xlabel('Duration Quantile (Sec)')
        else:
            # Запобігання помилці, якщо бінів все одно не вийшло
            ax6.text(0.5, 0.5, 'Not enough non-zero duration data to bin.', ha='center', va='center')
            ax6.set_title('Churn Rate by Onboarding Duration')
            
    else:
        # Якщо даних недостатньо, показуємо заглушку
        ax6.text(0.5, 0.5, 'Not enough non-zero duration data.', ha='center', va='center')
        ax6.set_title('Churn Rate by Onboarding Duration')
        
    ax6.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('churn_visualizations.png', dpi=300, bbox_inches='tight')
    print("  ✓ Збережено: churn_visualizations.png")

def train_and_compare_models(user_data):
    """Навчає та порівнює моделі ML"""
    print("\n🤖 [8/8] Навчання ML моделей...")
    
    # Підготовка даних
    known_data = user_data[user_data['is_churned'].notna()].copy()
    
    # Features
    feature_cols = ['events_24h', 'onboarding_duration_sec', 'skip_rate',
                    'active_days', 'messages', 'chats', 'errors', 'likes',
                    'dislikes', 'total_events', 'has_subscription', 'recency_days']
    
    # Encode categoricals
    le_goal = LabelEncoder()
    le_style = LabelEncoder()
    # Використовуємо fillna('unknown') та fillna('observer'), щоб уникнути помилок при transform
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
    
    # Використання class_weight='balanced' допомагає при дисбалансі класів
    lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    lr.fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)
    y_proba_lr = lr.predict_proba(X_test_sc)[:, 1]
    
    models_results['Logistic Regression'] = {
        'model': lr,
        'scaler': scaler,
        'accuracy': (y_pred_lr == y_test).mean(),
        'roc_auc': roc_auc_score(y_test, y_proba_lr),
        'f1': f1_score(y_test, y_pred_lr),
        'feature_columns': feature_cols,
        'encoders': {'goal': le_goal, 'style': le_style}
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
        'f1': f1_score(y_test, y_pred_rf),
        'feature_columns': feature_cols,
        'encoders': {'goal': le_goal, 'style': le_style}
    }
    
    # XGBoost
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, 
                                  eval_metric='logloss', scale_pos_weight=scale_pos)
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
    
    models_results['XGBoost'] = {
        'model': xgb_model,
        'scaler': None,
        'accuracy': (y_pred_xgb == y_test).mean(),
        'roc_auc': roc_auc_score(y_test, y_proba_xgb),
        'f1': f1_score(y_test, y_pred_xgb),
        'feature_columns': feature_cols,
        'encoders': {'goal': le_goal, 'style': le_style}
    }
    
    # Comparison
    print(f"\n  {'Model':<20} {'Accuracy':<12} {'ROC-AUC':<12} {'F1-Score':<12}")
    print("  " + "-"*60)
    
    best_name = max(models_results, key=lambda x: models_results[x]['roc_auc'])
    for name, res in models_results.items():
        # Виділяємо найкращий результат
        prefix = "🏆 " if name == best_name else "  "
        print(f"{prefix}{name:<18} {res['accuracy']:<12.3f} {res['roc_auc']:<12.3f} {res['f1']:<12.3f}")
    
    print(f"\n  ✓ Найкраща модель: {best_name}")
    
    # Feature Importance (для нелінійних моделей)
    if best_name != 'Logistic Regression':
        best_model = models_results[best_name]['model']
        imp = pd.DataFrame({
            'feature': feature_cols,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        print(f"\n  Топ-10 важливих features ({best_name}):")
        for _, row in imp.iterrows():
            print(f"      {row['feature']:<30} {row['importance']:.4f}")
    
    return {
        'all_models': models_results,
        'best_model': {'name': best_name, **models_results[best_name]},
    }, {'X_test': X_test, 'y_test': y_test}

def classify_na_users(user_data, best_model_dict):
    """Класифікує користувачів з NA в is_churned"""
    print("\n🔮 Класифікація NA користувачів...")
    
    na_users = user_data[user_data['is_churned'].isna()].copy()
    
    if len(na_users) == 0:
        print("  ℹ️ Немає користувачів з NA")
        return None
    
    print(f"  Користувачів з NA: {len(na_users)}")
    
    # Prepare features and encoders
    feature_cols = best_model_dict.get('feature_columns', [])
    le_goal = best_model_dict['encoders']['goal']
    le_style = best_model_dict['encoders']['style']
    
    # Обробка категоріальних змінних, які можуть не бути в класах моделі
    def safe_transform(le, val, default_val=-1):
        try:
            return le.transform([val])[0]
        except ValueError:
            return default_val
    
    na_users['goal_encoded'] = na_users['goal_category'].fillna('unknown').apply(
        lambda x: safe_transform(le_goal, x)
    )
    na_users['style_encoded'] = na_users['style'].fillna('observer').apply(
        lambda x: safe_transform(le_style, x)
    )
    
    X_na = na_users[feature_cols].fillna(0)
    
    # Predict
    model = best_model_dict['model']
    scaler = best_model_dict.get('scaler')
    
    if scaler:
        X_na_processed = scaler.transform(X_na)
    else:
        X_na_processed = X_na
    
    predictions = model.predict(X_na_processed)
    probabilities = model.predict_proba(X_na_processed)[:, 1]
    
    na_users['predicted_churn'] = predictions.astype(int)
    na_users['churn_probability'] = probabilities
    
    print(f"  ✓ Прогноз: Churned={sum(predictions)}, Retained={len(predictions)-sum(predictions)}")
    print(f"  ✓ Середня ймовірність churn: {probabilities.mean():.3f}")
    
    # Save
    na_users[['user_id', 'predicted_churn', 'churn_probability']].to_csv(
        'na_users_predictions.csv', index=False
    )
    print("  ✓ Збережено: na_users_predictions.csv")
    
    return na_users[['user_id', 'predicted_churn', 'churn_probability']]


def generate_recommendations(user_data, significant_features):
    """Генерує рекомендації на основі аналізу"""
    print("\n💡 Генерація рекомендацій...")
    
    known_data = user_data[user_data['is_churned'].notna()]
    churned = known_data[known_data['is_churned'] == 1.0]
    retained = known_data[known_data['is_churned'] == 0.0]
    
    recommendations = []
    
    # 1. Low engagement in first 24h (Critical for retention)
    if 'events_24h' in significant_features:
        ch_median = churned['events_24h'].median()
        ret_median = retained['events_24h'].median()
        recommendations.append({
            'problem': 'Низька критична активність в перші 24 години',
            'insight': f'Churned users: {ch_median:.0f} events vs Retained: {ret_median:.0f} events. Різниця критично значуща.',
            'action': 'A/B тест push-нотифікацій/tooltips, які заохочують перші 5-10 запитів у перший день (досягнення "Перший діалог")',
            'priority': 'HIGH'
        })
    
    # 2. High skip rate (Affects personalization)
    if 'skip_rate' in significant_features:
        high_skip_mean = known_data[known_data['skip_rate'] > 0.5]['is_churned'].mean()
        all_mean = known_data['is_churned'].mean()
        recommendations.append({
            'problem': 'Високий skip rate під час онбордингу',
            'insight': f'Користувачі з високим skip_rate (> 0.5) мають churn rate {high_skip_mean:.1%} (загальний {all_mean:.1%})',
            'action': 'Спростити онбординг до 2-3 ключових кроків. Додати опцію "Створити профіль пізніше" з подальшим нагадуванням',
            'priority': 'HIGH'
        })
    
    # 3. Low messages (Core product usage)
    if 'messages' in significant_features:
        ch_msg = churned['messages'].median()
        ret_msg = retained['messages'].median()
        recommendations.append({
            'problem': 'Користувачі які churn відправляють значно менше повідомлень',
            'insight': f'Churned: {ch_msg:.0f} messages vs Retained: {ret_msg:.0f} messages. Низьке використання продукту.',
            'action': 'Промпти/приклади запитів на головному екрані. Розширити функцію "History" для відчуття прогресу.',
            'priority': 'MEDIUM'
        })
    
    # 4. Specific goal categories (Product fit issues)
    goal_churn = known_data.groupby('goal_category')['is_churned'].agg(['mean', 'count'])
    # Знаходимо категорії з високим churn rate, але достатньою кількістю користувачів
    high_churn_goals = goal_churn[(goal_churn['count'] >= 50) & (goal_churn['mean'] > known_data['is_churned'].mean() * 1.1)].sort_values('mean', ascending=False).head(3)
    
    if len(high_churn_goals) > 0:
        recommendations.append({
            'problem': 'Високий churn для певних категорій цілей (Product-Market Fit)',
            'insight': f'Категорії з найвищим відносним churn: {", ".join(high_churn_goals.index.tolist())}',
            'action': 'Провести якісний аналіз (інтерв\'ю) користувачів цих категорій. Додати спеціалізовані моделі/інструменти для цих цілей.',
            'priority': 'MEDIUM'
        })

    # 5. Errors (Stability)
    if 'errors' in significant_features:
        error_churn = known_data[known_data['errors'] > 0]['is_churned'].mean()
        recommendations.append({
            'problem': 'Помилки під час використання (answer_error)',
            'insight': f'Користувачі з помилками мають churn rate {error_churn:.1%}',
            'action': 'Моніторинг та покращення стабільності API. При виникненні помилки - пропонувати допомогу або компенсацію (наприклад, +1 день free trial).',
            'priority': 'HIGH'
        })
    
    print(f"  ✓ Згенеровано {len(recommendations)} рекомендацій")
    return recommendations

# ============================================================================
# ГОЛОВНА ФУНКЦІЯ
# ============================================================================

def run_complete_churn_analysis(filepath):
    """
    Основна функція для виконання повного аналізу churn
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
    models, _ = train_and_compare_models(user_data)
    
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
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Отримуємо шлях до файлу
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        # Дефолтний шлях (ЗМІНІТЬ НА СВІЙ АБО ВИКОРИСТОВУЙТЕ АРГУМЕНТ!)
        filepath = "user_events_data.csv"
    
    if not os.path.exists(filepath):
        print(f"\n❌ ПОМИЛКА: Файл не знайдено: {filepath}")
        print("\nВикористання:")
        print("    python churn_analysis.py path/to/your/data.csv")
        print("\nАбо змініть дефолтний шлях у коді (рядок 'filepath = ...')")
        sys.exit(1)
    
    # Запуск аналізу
    results = run_complete_churn_analysis(filepath)
    
    # Виведення підсумку
    print("\n" + "="*80)
    print("📊 ПІДСУМОК РЕЗУЛЬТАТІВ АНАЛІЗУ")
    print("="*80)
    
    user_data = results['user_data']
    models = results['models']

    print(f"\n✅ Загальна кількість користувачів: {len(user_data):,}")
    print(f"✅ Churned (відомий): {(user_data['is_churned'] == 1.0).sum():,}")
    print(f"✅ Retained (відомий): {(user_data['is_churned'] == 0.0).sum():,}")
    print(f"✅ NA (прогнозовано): {user_data['is_churned'].isna().sum():,}")
    
    print(f"\n🤖 Найкраща модель: {models['best_model']['name']}")
    print(f"  ROC-AUC: {models['best_model']['roc_auc']:.3f}")
    print(f"  F1-Score: {models['best_model']['f1']:.3f}")
    
    print(f"\n💡 Згенеровано рекомендацій: {len(results['recommendations'])}")
    
    print("\n📁 Збережені файли:")
    print("  ✓ churn_visualizations.png (Візуалізації EDA)")
    print("  ✓ na_users_predictions.csv (Прогнози для NA)")
    print("  ✓ churn_recommendations.txt (Рекомендації)")
    
    print("\n" + "="*80)
    print("✅ ГОТОВО! ")
    print("="*80 + "\n")