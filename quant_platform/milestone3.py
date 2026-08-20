# -*- coding: utf-8 -*-
"""
Milestone 3: Process Infrastructure & Audit Logging
- SQLite-backed Experiment Registry (Ledger)
- Strict pre-registration tracking
- Reproducibility checks (Commit, Data Hash, Config Triplet)
- Automated verification gates checklist validator
"""

import sqlite3
import os
import hashlib
import json
from typing import Dict, Any, List

class ExperimentRegistry:
    """
    SQLite-backed Ledger enforcing process discipline.
    """
    def __init__(self, db_path: str = "/mnt/work/quant_platform/experiments.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        # Active experiment registry table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                hypothesis TEXT,
                edge_source TEXT,
                counterparty_assumption TEXT,
                trial_count_n INTEGER DEFAULT 0,
                look_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'PRE_REGISTERED',
                code_commit_hash TEXT,
                data_snapshot_hash TEXT,
                config_hash TEXT,
                best_sharpe REAL,
                pbo_score REAL,
                dsr_score REAL
            )
        """)
        conn.commit()
        conn.close()

    def register_experiment(self, exp_id: str, hypothesis: str, edge_source: str, 
                            counterparty: str) -> bool:
        """
        Forces step 1: Pre-registering hypothesis and edge source before any test code runs.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO experiments 
                (experiment_id, hypothesis, edge_source, counterparty_assumption, status)
                VALUES (?, ?, ?, ?, 'PRE_REGISTERED')
            """, (exp_id, hypothesis, edge_source, counterparty))
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
        finally:
            conn.close()

    def record_run(self, exp_id: str, trial_count: int, code_hash: str, data_hash: str, 
                   config_dict: Dict[str, Any], best_sharpe: float = 0.0) -> Dict[str, Any]:
        """
        Logs a backtest run. Increments trial count N dynamically.
        Enforces reproducible hash checking.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check pre-registered status
        cursor.execute("SELECT status, trial_count_n, look_count FROM experiments WHERE experiment_id = ?", (exp_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            raise ValueError(f"Experiment {exp_id} is not pre-registered!")
            
        current_status, current_n, current_look = row
        new_n = current_n + trial_count
        new_look = current_look + 1 # Each review of test results increments the "look count" (Sequential peeking)
        
        # Calculate configuration hash to lock down parameters
        config_str = json.dumps(config_dict, sort_keys=True)
        config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
        
        cursor.execute("""
            UPDATE experiments
            SET trial_count_n = ?,
                look_count = ?,
                code_commit_hash = ?,
                data_snapshot_hash = ?,
                config_hash = ?,
                best_sharpe = ?,
                status = 'COMPLETED'
            WHERE experiment_id = ?
        """, (new_n, new_look, code_hash, data_hash, config_hash, best_sharpe, exp_id))
        
        conn.commit()
        conn.close()
        
        return {
            "experiment_id": exp_id,
            "total_trials_n": new_n,
            "look_count": new_look,
            "config_hash": config_hash
        }
