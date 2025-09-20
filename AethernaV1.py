#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import time
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime  # Enlever timedelta si pas utilisé
from pathlib import Path
from typing import Dict, List  # Enlever Optional et Tuple si pas utilisés
from io import StringIO  # AJOUTER CETTE LIGNE !
import urllib.request

# Ces imports seront installés avec pip
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')



# ===============================================
# PARTIE 1: COLLECTEUR DE DONNÉES AUTOMATIQUE
# ===============================================

class DataCollector:
    """Collecte automatique de données depuis Football-Data.co.uk"""

    def __init__(self, cache_dir: Path = Path("aetherna_data")):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True)
        self.base_url = "https://www.football-data.co.uk/mmz4281"

        # Configuration des ligues
        self.LEAGUES = {
            "ENG1": ("E0", "Premier League"),
            "ESP1": ("SP1", "La Liga"),
            "GER1": ("D1", "Bundesliga"),
            "ITA1": ("I1", "Serie A"),
            "FRA1": ("F1", "Ligue 1"),
            "NED1": ("N1", "Eredivisie"),
            "BEL1": ("B1", "Belgian Pro League"),
            "POR1": ("P1", "Liga Portugal"),
            "TUR1": ("T1", "Super Lig"),
            "GRE1": ("G1", "Super League Greece"),
        }

        # Saisons disponibles
        self.SEASONS = [
            ("2425", "2024-25"),  # Saison en cours
            ("2324", "2023-24"),
            ("2223", "2022-23"),
            ("2122", "2021-22"),
            ("2021", "2020-21"),
        ]

    def download_season(self, league_id: str, season_code: str, season_name: str) -> pd.DataFrame:
        """Télécharge une saison complète"""
        try:
            code, league_name = self.LEAGUES[league_id]
            url = f"{self.base_url}/{season_code}/{code}.csv"

            # Télécharger avec urllib (pas de dépendance externe)
            response = urllib.request.urlopen(url)
            content = response.read().decode('ISO-8859-1')

            # Parser le CSV
            df = pd.read_csv(StringIO(content), on_bad_lines='skip')

            if len(df) == 0:
                return pd.DataFrame()

            # Standardiser les colonnes
            clean_df = pd.DataFrame()
            clean_df['domicile'] = df['HomeTeam'].astype(str)
            clean_df['exterieur'] = df['AwayTeam'].astype(str)

            # Gérer différents formats de date
            try:
                clean_df['date_match_utc'] = pd.to_datetime(df['Date'], dayfirst=True)
            except:
                try:
                    clean_df['date_match_utc'] = pd.to_datetime(df['Date'], format='%d/%m/%y')
                except:
                    clean_df['date_match_utc'] = pd.to_datetime(df['Date'])

            # Résultat
            clean_df['resultat'] = df['FTR'].map({'H': 'D', 'D': 'N', 'A': 'E'})

            # Score
            clean_df['buts_domicile'] = pd.to_numeric(df['FTHG'], errors='coerce').fillna(0).astype(int)
            clean_df['buts_exterieur'] = pd.to_numeric(df['FTAG'], errors='coerce').fillna(0).astype(int)

            # Métadonnées
            clean_df['id_ligue'] = league_id
            clean_df['saison'] = season_name

            # Cotes si disponibles (pour évaluation)
            if 'B365H' in df.columns:
                clean_df['cote_D'] = pd.to_numeric(df['B365H'], errors='coerce')
                clean_df['cote_N'] = pd.to_numeric(df['B365D'], errors='coerce')
                clean_df['cote_E'] = pd.to_numeric(df['B365A'], errors='coerce')

            # Filtrer les données valides
            clean_df = clean_df.dropna(subset=['resultat', 'date_match_utc'])

            return clean_df

        except Exception as e:
            print(f"    ✗ Erreur {league_id} {season_name}: {str(e)[:50]}")
            return pd.DataFrame()

    def collect_all_data(self, leagues: List[str] = None, seasons: List[tuple] = None) -> pd.DataFrame:
        """Collecte toutes les données disponibles"""
        if leagues is None:
            leagues = list(self.LEAGUES.keys())[:5]  # Top 5 ligues par défaut
        if seasons is None:
            seasons = self.SEASONS[:3]  # 3 dernières saisons par défaut

        print("\n📊 COLLECTE DES DONNÉES EN COURS...")
        print("=" * 50)

        all_data = []
        total = len(leagues) * len(seasons)
        current = 0

        for league_id in leagues:
            if league_id not in self.LEAGUES:
                continue

            print(f"\n📁 {self.LEAGUES[league_id][1]}:")

            for season_code, season_name in seasons:
                current += 1
                print(f"  [{current}/{total}] Saison {season_name}...", end="")

                df = self.download_season(league_id, season_code, season_name)

                if not df.empty:
                    all_data.append(df)
                    print(f" ✓ {len(df)} matchs")
                else:
                    print(" ✗")

                time.sleep(0.3)  # Pause pour éviter surcharge serveur

        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)
            final_df = final_df.sort_values('date_match_utc')

            # Sauvegarder
            output_file = self.cache_dir / "historique_complet.csv"
            final_df.to_csv(output_file, index=False)

            print("\n" + "=" * 50)
            print(f"✅ Collecte terminée: {len(final_df)} matchs")
            print(f"📅 Période: {final_df['date_match_utc'].min().date()} → {final_df['date_match_utc'].max().date()}")

            return final_df

        return pd.DataFrame()


# ===============================================
# PARTIE 2: MOTEUR DE PRÉDICTION AETHERNA V30
# ===============================================

@dataclass
class Config:
    """Configuration du système"""
    base_rating: float = 1500.0
    home_advantage: float = 60.0
    draw_base: float = 0.27
    draw_adj_max: float = 0.06
    decay_inactive_days: int = 180
    decay_alpha: float = 0.95
    k_new_team: float = 40.0
    k_upset: float = 30.0
    k_default: float = 20.0
    form_window: int = 5
    form_boost_scale: float = 100.0
    context_uncertainty_mix: dict = field(default_factory=lambda: {
        "derby": 0.10,
        "relegation": 0.06,
        "mid_week": 0.04
    })


class EloAdvanced:
    """Système ELO avancé avec déclin temporel et K dynamique"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ratings = defaultdict(lambda: cfg.base_rating)
        self.last_match = defaultdict(lambda: None)
        self.matches_played = defaultdict(int)

    @staticmethod
    def expected(rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def apply_decay(self, team: str, current_date: datetime):
        """Applique le déclin temporel si inactif"""
        last = self.last_match[team]
        if last is None:
            return

        days_inactive = (current_date - last).days
        if days_inactive > self.cfg.decay_inactive_days:
            # Régression vers la moyenne
            alpha = self.cfg.decay_alpha
            self.ratings[team] = self.ratings[team] * alpha + self.cfg.base_rating * (1 - alpha)

    def get_k_factor(self, team: str, is_upset: bool) -> float:
        """K-factor dynamique"""
        if self.matches_played[team] < 10:
            return self.cfg.k_new_team
        if is_upset:
            return self.cfg.k_upset
        return self.cfg.k_default

    def update(self, home: str, away: str, result: str, date: datetime):
        """Met à jour les ratings après un match"""
        # Appliquer decay
        self.apply_decay(home, date)
        self.apply_decay(away, date)

        # Calculer les expectances avec avantage domicile
        rating_home = self.ratings[home] + self.cfg.home_advantage
        rating_away = self.ratings[away]

        exp_home = self.expected(rating_home, rating_away)
        exp_away = 1.0 - exp_home

        # Score réel
        if result == "D":  # Victoire domicile
            score_home, score_away = 1.0, 0.0
        elif result == "E":  # Victoire extérieur
            score_home, score_away = 0.0, 1.0
        else:  # Nul
            score_home, score_away = 0.5, 0.5

        # Détecter upset
        is_upset_home = (score_home == 1.0 and exp_home < 0.4)
        is_upset_away = (score_away == 1.0 and exp_away < 0.4)

        # K-factors
        k_home = self.get_k_factor(home, is_upset_home)
        k_away = self.get_k_factor(away, is_upset_away)

        # Mise à jour ELO
        self.ratings[home] += k_home * (score_home - exp_home)
        self.ratings[away] += k_away * (score_away - exp_away)

        # Mettre à jour métadonnées
        self.last_match[home] = date
        self.last_match[away] = date
        self.matches_played[home] += 1
        self.matches_played[away] += 1

    def calculate_draw_prob(self, rating_diff: float) -> float:
        """Probabilité de nul dynamique"""
        base = self.cfg.draw_base
        adjustment = self.cfg.draw_adj_max * math.exp(-abs(rating_diff) / 100.0)
        return min(max(base + adjustment, 0.05), 0.40)

    def get_probabilities(self, home: str, away: str, date: datetime,
                          form_mult_home: float = 1.0, form_mult_away: float = 1.0) -> Dict[str, float]:
        """Calcule les probabilités de résultat"""
        # Appliquer decay
        self.apply_decay(home, date)
        self.apply_decay(away, date)

        # Ratings avec avantage domicile et forme
        rating_home = self.ratings[home] + self.cfg.home_advantage
        rating_away = self.ratings[away]

        # Ajustement forme
        rating_home += self.cfg.form_boost_scale * (form_mult_home - 1.0)
        rating_away += self.cfg.form_boost_scale * (form_mult_away - 1.0)

        # Probabilité de victoire sans nul
        prob_home_win = self.expected(rating_home, rating_away)

        # Probabilité de nul dynamique
        rating_diff = rating_home - rating_away
        prob_draw = self.calculate_draw_prob(rating_diff)

        # Ajuster pour le nul
        scale = 1.0 - prob_draw
        prob_home = prob_home_win * scale
        prob_away = (1.0 - prob_home_win) * scale

        probs = {"D": prob_home, "N": prob_draw, "E": prob_away}

        # Normaliser
        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}


@dataclass
class MatchPerformance:
    points: float
    expected_points: float


class FormAnalyzer:
    """Analyse de forme récente"""

    def __init__(self, window: int = 5):
        self.window = window
        self.history = defaultdict(lambda: deque(maxlen=window))

    def add_match(self, team: str, points: float, expected_points: float):
        self.history[team].append(MatchPerformance(points, expected_points))

    def get_multiplier(self, team: str) -> float:
        """Retourne un multiplicateur de forme [0.8, 1.2]"""
        hist = self.history[team]
        if not hist:
            return 1.0

        recent = list(hist)
        if not recent:
            return 1.0

        actual_points = sum(m.points for m in recent)
        expected_points = sum(m.expected_points for m in recent)

        if expected_points < 0.1:
            return 1.0

        # Multiplicateur basé sur performance vs attente
        raw_mult = 0.9 + 0.2 * (actual_points / expected_points)

        # Limiter entre 0.8 et 1.2
        return min(max(raw_mult, 0.8), 1.2)


class AethernaEngine:
    """Moteur principal Aetherna V30"""

    def __init__(self, config: Config = None):
        self.cfg = config or Config()
        self.elo = EloAdvanced(self.cfg)
        self.form = FormAnalyzer(self.cfg.form_window)
        self.trained = False

    def train(self, historique: pd.DataFrame):
        """Entraîne le modèle sur l'historique"""
        print("\n🎯 ENTRAÎNEMENT DU MODÈLE...")
        print("=" * 50)

        # Trier par date
        df = historique.copy()
        df['date'] = pd.to_datetime(df['date_match_utc'])
        df = df.sort_values('date')

        # Filtrer données valides
        df = df[df['resultat'].isin(['D', 'N', 'E'])]

        if len(df) == 0:
            print("❌ Aucune donnée valide pour l'entraînement")
            return

        # Entraînement séquentiel
        for idx, match in df.iterrows():
            home = match['domicile']
            away = match['exterieur']
            result = match['resultat']
            date = match['date']

            # Prédiction avant mise à jour (pour la forme)
            form_home = self.form.get_multiplier(home)
            form_away = self.form.get_multiplier(away)

            probs = self.elo.get_probabilities(home, away, date, form_home, form_away)

            # Points attendus
            exp_points_home = 3 * probs['D'] + 1 * probs['N']
            exp_points_away = 3 * probs['E'] + 1 * probs['N']

            # Points réels
            if result == 'D':
                points_home, points_away = 3.0, 0.0
            elif result == 'E':
                points_home, points_away = 0.0, 3.0
            else:
                points_home = points_away = 1.0

            # Mise à jour forme
            self.form.add_match(home, points_home, exp_points_home)
            self.form.add_match(away, points_away, exp_points_away)

            # Mise à jour ELO
            self.elo.update(home, away, result, date)

        self.trained = True

        # Statistiques
        n_teams = len(self.elo.ratings)
        ratings = list(self.elo.ratings.values())

        print(f"✅ Entraînement terminé:")
        print(f"   • {len(df)} matchs traités")
        print(f"   • {n_teams} équipes")
        print(f"   • Rating moyen: {np.mean(ratings):.0f}")
        print(f"   • Rating min/max: {min(ratings):.0f} / {max(ratings):.0f}")

    def predict(self, home: str, away: str, date: datetime = None) -> Dict:
        """Prédit le résultat d'un match"""
        if not self.trained:
            print("⚠️ Modèle non entraîné!")
            return {}

        if date is None:
            date = datetime.now()

        # Récupérer multiplicateurs de forme
        form_home = self.form.get_multiplier(home)
        form_away = self.form.get_multiplier(away)

        # Calculer probabilités
        probs = self.elo.get_probabilities(home, away, date, form_home, form_away)

        # Pick = résultat le plus probable
        pick = max(probs, key=probs.get)

        # Confiance basée sur l'entropie
        entropy = -sum(p * math.log(p + 1e-12) for p in probs.values())
        max_entropy = math.log(3)
        confidence = int(100 * (1 - entropy / max_entropy))

        return {
            'domicile': home,
            'exterieur': away,
            'prob_D': round(probs['D'], 4),
            'prob_N': round(probs['N'], 4),
            'prob_E': round(probs['E'], 4),
            'pick': pick,
            'confidence': confidence,
            'elo_home': round(self.elo.ratings[home], 1),
            'elo_away': round(self.elo.ratings[away], 1),
            'form_home': round(form_home, 2),
            'form_away': round(form_away, 2)
        }

    def predict_multiple(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Prédit plusieurs matchs"""
        predictions = []

        for _, match in matches.iterrows():
            pred = self.predict(
                match['domicile'],
                match['exterieur'],
                pd.to_datetime(match.get('date_match_utc', datetime.now()))
            )
            predictions.append(pred)

        return pd.DataFrame(predictions)

    def evaluate(self, test_data: pd.DataFrame) -> Dict:
        """Évalue les performances sur un ensemble de test"""
        if not self.trained:
            return {}

        predictions = self.predict_multiple(test_data)

        # Merger avec les vrais résultats
        merged = pd.merge(
            predictions,
            test_data[['domicile', 'exterieur', 'resultat']],
            on=['domicile', 'exterieur'],
            how='inner'
        )

        if len(merged) == 0:
            return {}

        # Métriques
        accuracy = (merged['pick'] == merged['resultat']).mean()

        # Log Loss
        probs = merged[['prob_D', 'prob_N', 'prob_E']].values
        y_true = merged['resultat'].map({'D': 0, 'N': 1, 'E': 2}).values

        log_loss = 0
        for i, y in enumerate(y_true):
            log_loss -= math.log(max(probs[i, y], 1e-12))
        log_loss /= len(y_true)

        return {
            'n_matches': len(merged),
            'accuracy': round(accuracy, 4),
            'log_loss': round(log_loss, 4)
        }

    def save_model(self, filepath: Path):
        """Sauvegarde le modèle"""
        model_data = {
            'config': asdict(self.cfg),
            'ratings': dict(self.elo.ratings),
            'last_match': {k: (v.isoformat() if v else None)
                           for k, v in self.elo.last_match.items()},
            'matches_played': dict(self.elo.matches_played),
            'form_history': {
                team: [{'points': m.points, 'expected_points': m.expected_points}
                       for m in matches]
                for team, matches in self.form.history.items()
            },
            'trained': self.trained
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, indent=2)

        print(f"💾 Modèle sauvegardé: {filepath}")

    def load_model(self, filepath: Path):
        """Charge un modèle sauvegardé"""
        with open(filepath, 'r', encoding='utf-8') as f:
            model_data = json.load(f)

        # Restaurer config
        self.cfg = Config(**model_data['config'])

        # Restaurer ELO
        self.elo = EloAdvanced(self.cfg)
        self.elo.ratings.update(model_data['ratings'])

        for team, last_match in model_data.get('last_match', {}).items():
            self.elo.last_match[team] = (datetime.fromisoformat(last_match)
                                         if last_match else None)

        self.elo.matches_played.update(model_data.get('matches_played', {}))

        # Restaurer forme
        self.form = FormAnalyzer(self.cfg.form_window)
        for team, history in model_data.get('form_history', {}).items():
            for match in history:
                self.form.add_match(team, match['points'], match['expected_points'])

        self.trained = model_data.get('trained', False)

        print(f"✅ Modèle chargé: {filepath}")


# ===============================================
# PARTIE 3: INTERFACE PRINCIPALE
# ===============================================

class AethernaApp:
    """Application principale Aetherna"""

    def __init__(self):
        self.data_dir = Path("aetherna_data")
        self.data_dir.mkdir(exist_ok=True)
        self.collector = DataCollector(self.data_dir)
        self.engine = AethernaEngine()
        self.data = None

    def run(self):
        """Lance l'application"""
        print("""
╔══════════════════════════════════════════════════╗
║              AETHERNA V30                        ║
║     Système de Prédiction Football               ║
║         avec Collecte Automatique                ║
╚══════════════════════════════════════════════════╝
        """)

        while True:
            print("\n" + "=" * 50)
            print("MENU PRINCIPAL")
            print("=" * 50)
            print("1. 📥 Télécharger/Mettre à jour les données")
            print("2. 🎯 Entraîner le modèle")
            print("3. 🔮 Faire des prédictions")
            print("4. 📊 Évaluer les performances")
            print("5. 💾 Sauvegarder le modèle")
            print("6. 📂 Charger un modèle")
            print("7. 🚀 Mode automatique (tout-en-un)")
            print("0. 🚪 Quitter")

            choix = input("\nVotre choix: ").strip()

            if choix == "1":
                self.download_data()
            elif choix == "2":
                self.train_model()
            elif choix == "3":
                self.make_predictions()
            elif choix == "4":
                self.evaluate_model()
            elif choix == "5":
                self.save_model()
            elif choix == "6":
                self.load_model()
            elif choix == "7":
                self.auto_mode()
            elif choix == "0":
                print("\n👋 Au revoir!")
                break
            else:
                print("⚠️ Choix invalide")

    def download_data(self):
        """Télécharge les données"""
        print("\n📥 TÉLÉCHARGEMENT DES DONNÉES")
        print("=" * 50)

        print("\nChoisir les ligues (séparées par des espaces):")
        print("Disponibles: ENG1 ESP1 GER1 ITA1 FRA1 NED1 BEL1 POR1 TUR1 GRE1")
        print("(Appuyez Entrée pour les 5 principales)")

        leagues_input = input("\nLigues: ").strip()
        if leagues_input:
            leagues = leagues_input.upper().split()
        else:
            leagues = ["ENG1", "ESP1", "GER1", "ITA1", "FRA1"]

        print("\nCombien de saisons? (1-5, défaut=3)")
        n_seasons = input("Saisons: ").strip()
        n_seasons = int(n_seasons) if n_seasons.isdigit() else 3
        n_seasons = min(max(n_seasons, 1), 5)

        seasons = self.collector.SEASONS[:n_seasons]

        self.data = self.collector.collect_all_data(leagues, seasons)

        if not self.data.empty:
            print(f"\n✅ Données chargées: {len(self.data)} matchs")

    def train_model(self):
        """Entraîne le modèle"""
        if self.data is None or self.data.empty:
            # Charger depuis le fichier si disponible
            hist_file = self.data_dir / "historique_complet.csv"
            if hist_file.exists():
                self.data = pd.read_csv(hist_file)
                print(f"📂 Données chargées depuis {hist_file}")
            else:
                print("⚠️ Aucune donnée disponible. Téléchargez d'abord les données.")
                return

        # Diviser en train/test (80/20)
        self.data = self.data.sort_values('date_match_utc')
        split = int(len(self.data) * 0.8)

        train_data = self.data.iloc[:split]
        test_data = self.data.iloc[split:]

        print(f"\n📊 Division des données:")
        print(f"   • Train: {len(train_data)} matchs")
        print(f"   • Test: {len(test_data)} matchs")

        # Entraîner
        self.engine.train(train_data)

        # Évaluer sur test
        if len(test_data) > 0:
            metrics = self.engine.evaluate(test_data)
            if metrics:
                print(f"\n📈 Performance sur test:")
                print(f"   • Accuracy: {metrics['accuracy']:.1%}")
                print(f"   • Log Loss: {metrics['log_loss']:.3f}")

    def make_predictions(self):
        """Fait des prédictions"""
        if not self.engine.trained:
            print("⚠️ Modèle non entraîné. Entraînez d'abord le modèle.")
            return

        print("\n🔮 PRÉDICTIONS")
        print("=" * 50)

        print("\n1. Prédire un match spécifique")
        print("2. Prédire les prochains matchs (à implémenter)")
        print("3. Retour")

        choix = input("\nChoix: ").strip()

        if choix == "1":
            home = input("\nÉquipe domicile: ").strip()
            away = input("Équipe extérieur: ").strip()

            if home and away:
                pred = self.engine.predict(home, away)

                if pred:
                    print(f"\n📊 Prédiction pour {home} vs {away}:")
                    print(f"   • Victoire domicile: {pred['prob_D']:.1%}")
                    print(f"   • Match nul: {pred['prob_N']:.1%}")
                    print(f"   • Victoire extérieur: {pred['prob_E']:.1%}")
                    print(f"   • Pick: {pred['pick']}")
                    print(f"   • Confiance: {pred['confidence']}%")
                    print(f"   • ELO: {home}={pred['elo_home']:.0f}, {away}={pred['elo_away']:.0f}")

    def evaluate_model(self):
        """Évalue le modèle"""
        if not self.engine.trained:
            print("⚠️ Modèle non entraîné")
            return

        if self.data is None or self.data.empty:
            hist_file = self.data_dir / "historique_complet.csv"
            if hist_file.exists():
                self.data = pd.read_csv(hist_file)
            else:
                print("⚠️ Aucune donnée disponible")
                return

        # Test sur les 20% derniers
        self.data = self.data.sort_values('date_match_utc')
        test_data = self.data.iloc[int(len(self.data) * 0.8):]

        metrics = self.engine.evaluate(test_data)

        if metrics:
            print(f"\n📊 ÉVALUATION SUR {metrics['n_matches']} MATCHS")
            print("=" * 50)
            print(f"Accuracy: {metrics['accuracy']:.1%}")
            print(f"Log Loss: {metrics['log_loss']:.3f}")

            # Analyser par confiance
            predictions = self.engine.predict_multiple(test_data)
            merged = pd.merge(
                predictions,
                test_data[['domicile', 'exterieur', 'resultat']],
                on=['domicile', 'exterieur']
            )

            # Grouper par niveau de confiance
            merged['correct'] = merged['pick'] == merged['resultat']
            merged['conf_bin'] = pd.cut(merged['confidence'], bins=[0, 33, 66, 100],
                                        labels=['Faible', 'Moyenne', 'Haute'])

            print("\n📈 Accuracy par niveau de confiance:")
            for level in ['Faible', 'Moyenne', 'Haute']:
                subset = merged[merged['conf_bin'] == level]
                if len(subset) > 0:
                    acc = subset['correct'].mean()
                    print(f"   {level}: {acc:.1%} ({len(subset)} matchs)")

    def save_model(self):
        """Sauvegarde le modèle"""
        if not self.engine.trained:
            print("⚠️ Modèle non entraîné")
            return

        filepath = self.data_dir / f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.engine.save_model(filepath)

    def load_model(self):
        """Charge un modèle"""
        models = list(self.data_dir.glob("model_*.json"))

        if not models:
            print("⚠️ Aucun modèle trouvé")
            return

        print("\nModèles disponibles:")
        for i, model in enumerate(models, 1):
            print(f"{i}. {model.name}")

        choix = input("\nNuméro du modèle: ").strip()

        if choix.isdigit() and 1 <= int(choix) <= len(models):
            self.engine.load_model(models[int(choix) - 1])

    def auto_mode(self):
        """Mode automatique : télécharge, entraîne et évalue"""
        print("\n🚀 MODE AUTOMATIQUE")
        print("=" * 50)
        print("Ce mode va:")
        print("1. Télécharger 3 saisons des 5 grandes ligues")
        print("2. Entraîner le modèle")
        print("3. Évaluer les performances")
        print("4. Sauvegarder le modèle")

        confirm = input("\nContinuer? [O/n]: ").strip().lower()

        if confirm != 'n':
            # Télécharger
            print("\n📥 Étape 1/4: Téléchargement...")
            self.data = self.collector.collect_all_data(
                ["ENG1", "ESP1", "GER1", "ITA1", "FRA1"],
                self.collector.SEASONS[:3]
            )

            if self.data.empty:
                print("❌ Échec du téléchargement")
                return

            # Entraîner
            print("\n🎯 Étape 2/4: Entraînement...")
            train_data = self.data.iloc[:int(len(self.data) * 0.8)]
            self.engine.train(train_data)

            # Évaluer
            print("\n📊 Étape 3/4: Évaluation...")
            test_data = self.data.iloc[int(len(self.data) * 0.8):]
            metrics = self.engine.evaluate(test_data)

            if metrics:
                print(f"\n✨ RÉSULTATS FINAUX:")
                print(f"   • Accuracy: {metrics['accuracy']:.1%}")
                print(f"   • Log Loss: {metrics['log_loss']:.3f}")

            # Sauvegarder
            print("\n💾 Étape 4/4: Sauvegarde...")
            filepath = self.data_dir / f"model_auto_{datetime.now().strftime('%Y%m%d')}.json"
            self.engine.save_model(filepath)

            print("\n✅ Mode automatique terminé!")

            # Recommandations
            if metrics and metrics['accuracy'] > 0.52:
                print("\n💡 Le modèle semble prometteur!")
                print("   Continuez à l'entraîner sur plus de données.")
            else:
                print("\n⚠️ Performances à améliorer.")
                print("   Essayez avec plus de données ou ajustez les paramètres.")


# ===============================================
# POINT D'ENTRÉE PRINCIPAL
# ===============================================

def main():
    """Point d'entrée principal"""
    try:
        app = AethernaApp()
        app.run()
    except KeyboardInterrupt:
        print("\n\n👋 Arrêt du programme")
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Pour PyCharm : définir le working directory sur le dossier du projet
    main()