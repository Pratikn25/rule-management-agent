# rule_management_chatbot_full_fixed.py
# Updated: UI contrast fixes + robust Snowflake query fetch (cursor-based) to fix before/after reliability.
# Run: streamlit run rule_management_chatbot_full_fixed.py

import streamlit as st
import pandas as pd
import snowflake.connector
from typing import TypedDict, Any, Optional, List, Dict
import google.generativeai as genai
import json
import re
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from contextlib import contextmanager
import traceback

# ---------------------------
# Configurable constants
# ---------------------------
RULE_TABLE = "RULE_MANAGER"
SALES_TABLE = "SALES"
BEFORE_AFTER_LIMIT = 100  # safety limit for queries shown in UI

# ---------------------------
# Page config & CSS (UI niceties, improved contrast)
# ---------------------------
st.set_page_config(page_title="Agentic AI Rule Manager (Snowflake)", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    .main-header { font-size: 28px; font-weight:700; color:#7c3aed; margin-bottom:8px; }
    .workflow-step { padding:8px 12px; border:1px solid #e6e6e6; border-radius:8px; margin-bottom:6px; color: #e6e6e6; }
    .active-step { background:#f3e8ff; border-color:#7c3aed; font-weight:600; color: #0f172a; }
    .user-msg { background: linear-gradient(90deg,#eef2ff,#eef6ff); border-left:6px solid #4f46e5; padding:12px; border-radius:8px; margin:8px 0; color: #0f172a; }
    .agent-msg { background:#ecfeff; border-left:6px solid #7c3aed; padding:12px; border-radius:8px; margin:8px 0; color: #0f172a; }
    .clarify-msg { background:#fff7ed; border-left:6px solid #f59e0b; padding:12px; border-radius:8px; margin:8px 0; color: #0f172a; }
    .ok { background:#ecfdf5; border-left:6px solid #10b981; padding:10px; border-radius:8px; margin:8px 0; color: #0f172a; }
    .err { background:#fff1f2; border-left:6px solid #ef4444; padding:10px; border-radius:8px; margin:8px 0; color: #0f172a; }
    .chip { display:inline-block; padding:4px 10px; border-radius:999px; border:1px solid #e5e7eb; margin-right:6px; background:#f8fafc; color:#0f172a }
    /* Make code blocks dark-mode friendly in Streamlit too */
    .stCodeBlock pre { color: #0f172a !important; background: #f8fafc !important; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-header">Agentic AI Rule Management System — Snowflake Edition</div>', unsafe_allow_html=True)
st.markdown("Use natural language to update the rule. The agent will identify a rule, show before/after, and update both `ATTRIBUTE_VALUE` and `SQL_QUERY` after confirmation.")

# ---------------------------
# State definition
# ---------------------------
class AgentState(TypedDict):
    messages: List[Any]
    current_step: str
    user_query: str
    understood_intent: str
    needs_clarification: bool
    clarification_questions: List[str]
    candidate_rules: List[Dict[str, Any]]
    selected_rule_key: Optional[str]
    identified_rule: Dict[str, Any]
    generated_sql: str
    original_sql_query: str
    updated_sql_query: str
    before_results: Optional[pd.DataFrame]
    after_results: Optional[pd.DataFrame]
    preview_data: Optional[pd.DataFrame]
    confirmation_received: bool
    execution_result: str
    error_message: str
    snowflake_connected: bool
    all_rules: Optional[pd.DataFrame]
    rule_columns: List[str]
    sales_columns: List[str]

# ---------------------------
# Snowflake manager (robust execute_query using cursor)
# ---------------------------
class SnowflakeManager:
    def __init__(self, account: str, username: str, password: str, warehouse: str, database: str, schema: str, role: str = None, region: str = None):
        self.account = account.replace(".snowflakecomputing.com", "").strip()
        self.user = username
        self.password = password
        self.warehouse = warehouse
        self.database = database
        self.schema = schema
        self.role = role if role else None
        self.region = region if region else None
        self.conn = None

    @contextmanager
    def get_connection(self):
        params = {
            "account": self.account,
            "user": self.user,
            "password": self.password,
            "warehouse": self.warehouse,
            "database": self.database,
            "schema": self.schema,
            "login_timeout": 60,
            "network_timeout": 60,
            "client_session_keep_alive": True,
            "validate_default_parameters": True,
            "autocommit": True,
        }
        if self.role:
            params["role"] = self.role
        if self.region and "." not in self.account:
            params["region"] = self.region
        try:
            self.conn = snowflake.connector.connect(**params)
            yield self.conn
        finally:
            try:
                if self.conn:
                    self.conn.close()
            except Exception:
                pass

    def test_connection(self) -> bool:
        try:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute("SELECT 1")
                _ = cur.fetchall()
            return True
        except Exception as e:
            st.error(f"Connection test failed: {e}")
            return False

    def get_table_columns(self, table_name: str) -> List[str]:
        try:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(f"DESCRIBE TABLE {table_name}")
                rows = cur.fetchall()
                return [r[0] for r in rows]
        except Exception as e:
            st.error(f"Error getting columns for {table_name}: {e}")
            return []

    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute a SELECT query using cursor and return a pandas DataFrame.
           This is more robust than pd.read_sql with Snowflake connector in some environments.
        """
        try:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(query)
                rows = cur.fetchall()
                cols = [c[0] for c in cur.description] if cur.description else []
                if rows:
                    df = pd.DataFrame(rows, columns=cols)
                else:
                    # Return empty DF with column names when possible
                    df = pd.DataFrame(columns=cols)
                return df
        except Exception as e:
            st.error(f"Query execution error: {e}")
            return pd.DataFrame()

    def execute_update(self, query: str) -> tuple[bool, str, int]:
        try:
            with self.get_connection() as conn:
                cur = conn.cursor()
                cur.execute(query)
                rows_affected = cur.rowcount
                conn.commit()
                return True, f"Successfully updated {rows_affected} row(s).", rows_affected
        except Exception as e:
            return False, f"Error executing update: {e}", 0

# ---------------------------
# Workflow implementation (unchanged behavior)
# ---------------------------
class RuleManagementWorkflow:
    def __init__(self, sf_manager: SnowflakeManager, gemini_api_key: Optional[str] = None):
        self.sf = sf_manager
        self.llm = None
        if gemini_api_key:
            try:
                genai.configure(api_key=gemini_api_key)
                self.llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", google_api_key=gemini_api_key, temperature=0)
            except Exception as e:
                st.warning(f"Gemini init failed: {e}. Falling back to heuristics.")
                self.llm = None

        self.graph = self.build_graph().compile()

    def build_graph(self) -> StateGraph:
        g = StateGraph(AgentState)

        g.add_node("access_database", self.access_database)
        g.add_node("get_user_input", self.get_user_input)
        g.add_node("understand_intent", self.understand_intent)
        g.add_node("ask_clarification", self.ask_clarification)
        g.add_node("identify_rule", self.identify_rule)
        g.add_node("generate_updated_sql", self.generate_updated_sql)
        g.add_node("run_before_after", self.run_before_after)
        g.add_node("get_confirmation", self.get_confirmation)
        g.add_node("execute_update", self.execute_update)
        g.add_node("show_results", self.show_results)
        g.add_node("handle_error", self.handle_error)

        g.set_entry_point("access_database")

        g.add_conditional_edges("access_database", self.cond_db, {"connected": "get_user_input", "failed": "handle_error"})
        g.add_conditional_edges("get_user_input", self.cond_user_input, {"has_input": "understand_intent", "waiting": END, "error": "handle_error"})
        g.add_conditional_edges("understand_intent", self.cond_intent, {"ok": "identify_rule", "clarify": "ask_clarification", "error": "handle_error"})
        g.add_conditional_edges("ask_clarification", self.cond_clarify, {"answered": "identify_rule", "waiting": END, "error": "handle_error"})
        g.add_conditional_edges("identify_rule", self.cond_identify, {"found": "generate_updated_sql", "candidates": "ask_clarification", "error": "handle_error"})
        g.add_conditional_edges("generate_updated_sql", self.cond_sql_gen, {"success": "run_before_after", "error": "handle_error"})
        g.add_conditional_edges("run_before_after", self.cond_before_after, {"success": "get_confirmation", "error": "handle_error"})
        g.add_conditional_edges("get_confirmation", self.cond_confirm, {"execute": "execute_update", "waiting": END, "error": "handle_error"})
        g.add_edge("execute_update", "show_results")
        g.add_edge("show_results", END)
        g.add_edge("handle_error", END)

        return g

    # Condition checkers (same logic)
    def cond_db(self, state: AgentState) -> str:
        return "connected" if state.get("snowflake_connected") else "failed"

    def cond_user_input(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        return "has_input" if state.get("user_query", "").strip() else "waiting"

    def cond_intent(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        if state.get("understood_intent"):
            return "ok"
        return "clarify" if state.get("needs_clarification", False) else "ok"

    def cond_clarify(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        return "answered" if state.get("selected_rule_key") else "waiting"

    def cond_identify(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        if state.get("identified_rule", {}).get("found"):
            return "found"
        if state.get("candidate_rules"):
            return "candidates"
        return "candidates"

    def cond_sql_gen(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        return "success" if state.get("updated_sql_query") else "error"

    def cond_before_after(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        return "success" if state.get("before_results") is not None and state.get("after_results") is not None else "error"

    def cond_confirm(self, state: AgentState) -> str:
        if state.get("error_message"):
            return "error"
        return "execute" if state.get("confirmation_received") else "waiting"

    # Workflow nodes (behavior preserved)
    def access_database(self, state: AgentState) -> AgentState:
        state["current_step"] = "access_database"
        state["error_message"] = ""
        try:
            if self.sf.test_connection():
                state["snowflake_connected"] = True
                state["current_step"] = "get_user_input"
                state["rule_columns"] = self.sf.get_table_columns(RULE_TABLE)
                state["sales_columns"] = self.sf.get_table_columns(SALES_TABLE)
                all_rules = self.sf.execute_query(f"SELECT * FROM {RULE_TABLE} LIMIT 10000")
                state["all_rules"] = all_rules
                # Prevent duplicate "connected" messages
                if not any("Connected to Snowflake" in str(m.content) for m in state.get("messages", [])):
                    msg = f"✅ Connected to Snowflake. Loaded {0 if all_rules is None else len(all_rules)} rules."
                    state["messages"].append(AIMessage(content=msg))
            else:
                state["snowflake_connected"] = False
                state["error_message"] = "Failed to connect to Snowflake"
        except Exception as e:
            state["error_message"] = f"access_database error: {e}"
        return state

    def get_user_input(self, state: AgentState) -> AgentState:
        state["current_step"] = "get_user_input"
        if not state.get("user_query", "").strip():
            if not any("Please describe what rule you want to change" in str(m.content) for m in state.get("messages", [])):
                state["messages"].append(AIMessage(content="Please describe what rule you want to change. E.g., 'Change high value threshold to 100000'"))
        return state

    def understand_intent(self, state: AgentState) -> AgentState:
        state["current_step"] = "understand_intent"
        try:
            all_rules = state.get("all_rules", pd.DataFrame())
            if self.llm and isinstance(all_rules, pd.DataFrame) and not all_rules.empty:
                intent = self._intent_llm(state["user_query"], all_rules)
            else:
                intent = self._intent_fallback(state["user_query"], all_rules)
            state["understood_intent"] = intent.get("intent", "")
            state["needs_clarification"] = intent.get("needs_clarification", False)
            if state["needs_clarification"]:
                state["clarification_questions"] = intent.get("questions", [])
                state["messages"].append(AIMessage(content="I need clarification: " + " ".join(state["clarification_questions"])))
            else:
                state["messages"].append(AIMessage(content=f"I understand: {state['understood_intent']}"))
        except Exception as e:
            state["error_message"] = f"understand_intent error: {e}"
        return state

    def ask_clarification(self, state: AgentState) -> AgentState:
        state["current_step"] = "ask_clarification"
        return state

    def identify_rule(self, state: AgentState) -> AgentState:
        state["current_step"] = "identify_rule"
        try:
            rules_df = state.get("all_rules", pd.DataFrame())
            if rules_df is None or rules_df.empty:
                state["error_message"] = "No rules in RULE_MANAGER table."
                return state

            if state.get("selected_rule_key"):
                row = self._row_by_key(rules_df, state["selected_rule_key"])
                if row is not None:
                    state["identified_rule"] = {"found": True, "rule_data": row.to_dict(), "confidence": 1.0}
                    state["original_sql_query"] = row.get("SQL_QUERY", "")
                    state["candidate_rules"] = []
                    state["messages"].append(AIMessage(content=f"Using rule: {row.get('ATTRIBUTE_CODE','')}"))
                    return state

            candidates = self._top_rule_candidates(state.get("user_query", ""), rules_df, top_n=3)
            if len(candidates) == 1 and candidates[0][0] >= 0.6:
                score, idx = candidates[0]
                row = rules_df.iloc[idx]
                state["identified_rule"] = {"found": True, "rule_data": row.to_dict(), "confidence": float(score)}
                state["original_sql_query"] = row.get("SQL_QUERY", "")
                state["candidate_rules"] = []
                state["messages"].append(AIMessage(content=f"Identified rule: {row.get('ATTRIBUTE_CODE','')} (confidence {score:.2f})"))
            else:
                cand_list = []
                for sc, idx in candidates:
                    r = rules_df.iloc[idx]
                    cand_list.append({
                        "score": float(sc),
                        "DASHBOARD_NAME": str(r.get("DASHBOARD_NAME", "")),
                        "VIEW_NAME": str(r.get("VIEW_NAME", "")),
                        "ATTRIBUTE_CODE": str(r.get("ATTRIBUTE_CODE", "")),
                        "ATTRIBUTE_DESC": str(r.get("ATTRIBUTE_DESC", "")),
                        "ATTRIBUTE_VALUE": str(r.get("ATTRIBUTE_VALUE", "")),
                        "SQL_QUERY": str(r.get("SQL_QUERY", "")),
                    })
                state["candidate_rules"] = cand_list
                state["identified_rule"] = {"found": False}
                if cand_list:
                    state["messages"].append(AIMessage(content="I found multiple possible rules. Please pick one from the options."))
                else:
                    state["messages"].append(AIMessage(content="I couldn't find matching rules. Please provide more details (rule code or dashboard/view)."))
        except Exception as e:
            state["error_message"] = f"identify_rule error: {e}"
        return state

    def generate_updated_sql(self, state: AgentState) -> AgentState:
        state["current_step"] = "generate_updated_sql"
        try:
            identified = state.get("identified_rule", {})
            if not identified.get("found"):
                state["error_message"] = "No rule selected"
                return state
            rule = identified["rule_data"]
            original_sql = rule.get("SQL_QUERY", "")

            if self.llm and original_sql:
                updated_sql = self._gen_sql_llm(state["user_query"], original_sql, rule)
            else:
                updated_sql = self._gen_sql_fallback(state["user_query"], original_sql, rule)

            updated_sql = self._ensure_limit(updated_sql, BEFORE_AFTER_LIMIT)
            state["updated_sql_query"] = updated_sql
            state["original_sql_query"] = original_sql

            new_value = self._extract_new_value(state["user_query"], rule)
            state["generated_sql"] = self._make_update_stmt(rule, new_value)

            state["messages"].append(AIMessage(content="Prepared updated SQL and attribute update. Running before/after next."))
        except Exception as e:
            state["error_message"] = f"generate_updated_sql error: {e}"
        return state

    def run_before_after(self, state: AgentState) -> AgentState:
        state["current_step"] = "run_before_after"
        try:
            orig = state.get("original_sql_query", "") or ""
            updated = state.get("updated_sql_query", "") or ""

            orig_q = self._ensure_limit(orig, BEFORE_AFTER_LIMIT) if orig else ""
            upd_q = self._ensure_limit(updated, BEFORE_AFTER_LIMIT) if updated else ""

            before_df = self.sf.execute_query(orig_q) if orig_q else pd.DataFrame()
            after_df  = self.sf.execute_query(upd_q)  if upd_q else pd.DataFrame()

            state["before_results"] = before_df
            state["after_results"] = after_df

            rule = state.get("identified_rule", {}).get("rule_data", {})
            proposed_val = self._extract_new_value(state.get("user_query", ""), rule)
            state["preview_data"] = pd.DataFrame([{
                "DASHBOARD_NAME": rule.get("DASHBOARD_NAME"),
                "VIEW_NAME": rule.get("VIEW_NAME"),
                "ATTRIBUTE_CODE": rule.get("ATTRIBUTE_CODE"),
                "CURRENT_VALUE": rule.get("ATTRIBUTE_VALUE"),
                "PROPOSED_VALUE": proposed_val
            }])

            # append debugging message if zero rows for clarity
            before_count = len(before_df) if before_df is not None else 0
            after_count = len(after_df) if after_df is not None else 0
            state["messages"].append(AIMessage(content=f"Before rows: {before_count}; After rows: {after_count}."))

            if before_count == 0:
                state["messages"].append(AIMessage(content=f"Executed original SQL (preview shown in UI): {orig_q}"))
            if after_count == 0:
                state["messages"].append(AIMessage(content=f"Executed updated SQL (preview shown in UI): {upd_q}"))

        except Exception as e:
            state["error_message"] = f"run_before_after error: {e}"
        return state

    def get_confirmation(self, state: AgentState) -> AgentState:
        state["current_step"] = "get_confirmation"
        state["messages"].append(AIMessage(content="Please confirm to apply the change to RULE_MANAGER (updates both ATTRIBUTE_VALUE and SQL_QUERY)."))
        return state

    def execute_update(self, state: AgentState) -> AgentState:
        state["current_step"] = "execute_update"
        try:
            rule = state.get("identified_rule", {}).get("rule_data", {})
            if not rule:
                state["error_message"] = "No rule to update"
                return state

            update_attr_sql = state.get("generated_sql", "")
            update_query_sql = self._make_update_sql_query_stmt(rule, state.get("updated_sql_query", ""))

            ok1, msg1, rows1 = self.sf.execute_update(update_attr_sql)
            ok2, msg2, rows2 = self.sf.execute_update(update_query_sql)

            if ok1 and ok2:
                state["execution_result"] = f"Success: {msg1} {msg2}"
                state["messages"].append(AIMessage(content=state["execution_result"]))
            else:
                state["execution_result"] = f"Partial/Fail: {msg1} {msg2}"
                state["messages"].append(AIMessage(content=state["execution_result"]))
        except Exception as e:
            traceback_str = traceback.format_exc()
            state["error_message"] = f"execute_update error: {e}\n{traceback_str}"
        return state

    def show_results(self, state: AgentState) -> AgentState:
        state["current_step"] = "show_results"
        return state

    def handle_error(self, state: AgentState) -> AgentState:
        state["current_step"] = "handle_error"
        err = state.get("error_message", "Unknown error")
        state["messages"].append(AIMessage(content=f"Workflow error: {err}"))
        return state

    # ---------- Helper functions (LLM + heuristics + SQL helpers) ----------
    def _intent_llm(self, user_query: str, all_rules: pd.DataFrame) -> dict:
        summary = []
        try:
            for _, r in all_rules.head(25).iterrows():
                summary.append(f"- {r.get('DASHBOARD_NAME','')}.{r.get('VIEW_NAME','')}.{r.get('ATTRIBUTE_CODE','')}: {r.get('ATTRIBUTE_DESC','')} (Current: {r.get('ATTRIBUTE_VALUE','')})")
            prompt = f"""
You are an assistant that maps natural language requests to rule edits.
Here are some sample rules:
{chr(10).join(summary)}

User request: "{user_query}"

Return JSON exactly:
{{"intent": "<short description>", "needs_clarification": true|false, "questions": ["list of clarification questions if needed"]}}
"""
            resp = self.llm.invoke([SystemMessage(content=prompt)])
            return json.loads(resp.content)
        except Exception:
            return self._intent_fallback(user_query, all_rules)

    def _intent_fallback(self, user_query: str, all_rules: Optional[pd.DataFrame]) -> dict:
        q = user_query.lower()
        if any(token in q for token in ["threshold", "limit", "top", "count", ">= ", "<= ", "greater", "less"]):
            has_num = bool(re.search(r"\d+", user_query))
            return {"intent": "Update numeric threshold/top-N", "needs_clarification": not has_num, "questions": ["Which rule (ATTRIBUTE_CODE) should I update?"] if not has_num else []}
        if any(token in q for token in ["region", "area", "location", "include", "add"]):
            return {"intent": "Update region list or categorical list", "needs_clarification": False, "questions": []}
        return {"intent": user_query[:120], "needs_clarification": True, "questions": ["Which rule are you referring to (ATTRIBUTE_CODE or dashboard/view)?"]}

    def _gen_sql_llm(self, user_query: str, original_sql: str, rule: Dict[str, Any]) -> str:
        prompt = f"""
Modify the SQL query based on the user's requested rule change.

Rule: {rule.get('ATTRIBUTE_CODE')} - {rule.get('ATTRIBUTE_DESC')} (current: {rule.get('ATTRIBUTE_VALUE')})
Original SQL:
{original_sql}

User: {user_query}

Return ONLY the updated SQL.
"""
        try:
            resp = self.llm.invoke([SystemMessage(content=prompt)])
            return resp.content.strip()
        except Exception:
            return self._gen_sql_fallback(user_query, original_sql, rule)

    def _gen_sql_fallback(self, user_query: str, original_sql: str, rule: Dict[str, Any]) -> str:
        sql = original_sql or f"SELECT * FROM {SALES_TABLE}"
        q = user_query.lower()
        nums = re.findall(r"\d+", user_query)
        if nums and re.search(r"(>=|<=|>|<|=)\s*\d+", sql, flags=re.IGNORECASE):
            new_num = nums[-1]
            try:
                updated = re.sub(r"(>=|<=|>|<|=)\s*\d+", rf"\1 {new_num}", sql, flags=re.IGNORECASE)
                return updated
            except Exception:
                pass
        if any(tok in q for tok in ["top ", "limit "]) and nums:
            new_num = nums[-1]
            if re.search(r"limit\s+\d+", sql, flags=re.IGNORECASE):
                sql = re.sub(r"limit\s+\d+", f"LIMIT {new_num}", sql, flags=re.IGNORECASE)
            else:
                sql = sql.rstrip("; \n") + f" LIMIT {new_num}"
            return sql
        m = re.search(r"(?:add|include)\s+([a-z0-9,\s-]+)", q)
        if m:
            vals_raw = m.group(1)
            vals = [v.strip().upper() for v in vals_raw.split(",") if v.strip()]
            if vals:
                in_list = ",".join([f"'{v}'" for v in vals])
                if re.search(r"REGION\s+IN\s*\([^)]*\)", sql, flags=re.IGNORECASE):
                    sql = re.sub(r"REGION\s+IN\s*\([^)]*\)", lambda _: f"REGION IN ({in_list})", sql, flags=re.IGNORECASE)
                else:
                    if re.search(r"\bWHERE\b", sql, flags=re.IGNORECASE):
                        sql = re.sub(r"(\bWHERE\b)", f"\\1 REGION IN ({in_list}) AND", sql, count=1, flags=re.IGNORECASE)
                    else:
                        sql = sql.rstrip("; \n") + f" WHERE REGION IN ({in_list})"
                return sql
        return sql

    def _extract_new_value(self, user_query: str, rule: Dict[str, Any]) -> str:
        nums = re.findall(r"\d+", user_query)
        if nums:
            return nums[-1]
        parts = user_query.split()
        if "to" in parts:
            idx = parts.index("to")
            if idx + 1 < len(parts):
                return parts[idx + 1].strip(",.;")
        m = re.search(r"(?:add|include)\s+([a-z0-9,\s-]+)", user_query.lower())
        if m:
            return m.group(1).strip()
        return "Updated_via_agent"

    def _ensure_limit(self, sql: str, limit: int) -> str:
        if not sql:
            return sql
        if re.search(r"\blimit\s+\d+\b", sql, flags=re.IGNORECASE):
            return sql
        return sql.rstrip("; \n") + f" LIMIT {limit}"

    def _row_by_key(self, df: pd.DataFrame, key: str) -> Optional[pd.Series]:
        try:
            d, v, a = key.split("|||")
            mask = (df["DASHBOARD_NAME"].astype(str) == d) & (df["VIEW_NAME"].astype(str) == v) & (df["ATTRIBUTE_CODE"].astype(str) == a)
            res = df[mask]
            if not res.empty:
                return res.iloc[0]
        except Exception:
            return None
        return None

    def _key_of_row(self, row: pd.Series) -> str:
        return f"{str(row.get('DASHBOARD_NAME',''))}|||{str(row.get('VIEW_NAME',''))}|||{str(row.get('ATTRIBUTE_CODE',''))}"

    def _score_rule(self, query: str, row: pd.Series) -> float:
        text = " ".join([
            str(row.get("DASHBOARD_NAME", "")),
            str(row.get("VIEW_NAME", "")),
            str(row.get("ATTRIBUTE_CODE", "")),
            str(row.get("ATTRIBUTE_DESC", "")),
            str(row.get("ATTRIBUTE_VALUE", "")),
        ]).lower()
        tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
        if not tokens:
            return 0.0
        hits = sum(1 for t in tokens if t in text)
        nums = re.findall(r"\d+", query)
        for n in nums:
            if n in text:
                hits += 1.5
        score = min(1.0, hits / max(1.0, len(tokens)))
        return float(score)

    def _top_rule_candidates(self, query: str, df: pd.DataFrame, top_n: int = 3) -> List[tuple]:
        scores = []
        for idx, row in df.iterrows():
            sc = self._score_rule(query, row)
            if sc > 0.0:
                scores.append((sc, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:top_n]

    def _escape_sql_literal(self, s: Optional[str]) -> str:
        if s is None:
            return ""
        return str(s).replace("'", "''")

    def _make_update_stmt(self, rule: Dict[str, Any], new_value: str) -> str:
        d = rule.get("DASHBOARD_NAME", "")
        v = rule.get("VIEW_NAME", "")
        a = rule.get("ATTRIBUTE_CODE", "")
        d_esc = self._escape_sql_literal(d)
        v_esc = self._escape_sql_literal(v)
        a_esc = self._escape_sql_literal(a)
        val_esc = self._escape_sql_literal(new_value)
        update_sql = (
            "UPDATE " + RULE_TABLE + " "
            f"SET ATTRIBUTE_VALUE = '{val_esc}' "
            f"WHERE DASHBOARD_NAME = '{d_esc}' AND VIEW_NAME = '{v_esc}' AND ATTRIBUTE_CODE = '{a_esc}'"
        )
        return update_sql

    def _make_update_sql_query_stmt(self, rule: Dict[str, Any], new_sql: str) -> str:
        d = rule.get("DASHBOARD_NAME", "")
        v = rule.get("VIEW_NAME", "")
        a = rule.get("ATTRIBUTE_CODE", "")
        d_esc = self._escape_sql_literal(d)
        v_esc = self._escape_sql_literal(v)
        a_esc = self._escape_sql_literal(a)
        sql_esc = self._escape_sql_literal(new_sql)
        update_sql = (
            "UPDATE " + RULE_TABLE + " "
            f"SET SQL_QUERY = '{sql_esc}' "
            f"WHERE DASHBOARD_NAME = '{d_esc}' AND VIEW_NAME = '{v_esc}' AND ATTRIBUTE_CODE = '{a_esc}'"
        )
        return update_sql

# ---------------------------
# Streamlit UI wiring (unchanged flow)
# ---------------------------
def init_session_state():
    if "workflow_state" not in st.session_state:
        st.session_state.workflow_state = {
            "messages": [],
            "current_step": "access_database",
            "user_query": "",
            "understood_intent": "",
            "needs_clarification": False,
            "clarification_questions": [],
            "candidate_rules": [],
            "selected_rule_key": None,
            "identified_rule": {},
            "generated_sql": "",
            "original_sql_query": "",
            "updated_sql_query": "",
            "before_results": None,
            "after_results": None,
            "preview_data": None,
            "confirmation_received": False,
            "execution_result": "",
            "error_message": "",
            "snowflake_connected": False,
            "all_rules": None,
            "rule_columns": [],
            "sales_columns": []
        }

init_session_state()

# Sidebar for connection + settings
with st.sidebar:
    st.header("Configuration")
    st.subheader("Snowflake Connection")
    st.info("Account examples: abc12345.us-east-1 or orgname-account (omit .snowflakecomputing.com)")
    sf_account = st.text_input("Account Identifier")
    sf_user = st.text_input("Username")
    sf_pass = st.text_input("Password", type="password")
    sf_wh = st.text_input("Warehouse", value="COMPUTE_WH")
    sf_db = st.text_input("Database", value="RULES_DB")
    sf_schema = st.text_input("Schema", value="PUBLIC")

    with st.expander("Advanced"):
        sf_role = st.text_input("Role (optional)")
        sf_region = st.text_input("Region (optional)")

    st.subheader("AI / Model")
    gemini_key = st.text_input("Gemini API Key (optional)", type="password")

    if st.button("Test Snowflake Connection & Initialize Workflow"):
        if not (sf_account and sf_user and sf_pass):
            st.error("Please provide Account, Username and Password.")
        else:
            sfm = SnowflakeManager(sf_account, sf_user, sf_pass, sf_wh, sf_db, sf_schema, sf_role, sf_region)
            wf = RuleManagementWorkflow(sfm, gemini_key)
            st.session_state.workflow = wf
            try:
                base_state: AgentState = {
                    "messages": [],
                    "current_step": "access_database",
                    "user_query": "",
                    "understood_intent": "",
                    "needs_clarification": False,
                    "clarification_questions": [],
                    "candidate_rules": [],
                    "selected_rule_key": None,
                    "identified_rule": {},
                    "generated_sql": "",
                    "original_sql_query": "",
                    "updated_sql_query": "",
                    "before_results": None,
                    "after_results": None,
                    "preview_data": None,
                    "confirmation_received": False,
                    "execution_result": "",
                    "error_message": "",
                    "snowflake_connected": False,
                    "all_rules": None,
                    "rule_columns": [],
                    "sales_columns": []
                }
                res_state = st.session_state.workflow.graph.invoke(base_state)
                st.session_state.workflow_state = res_state
                st.success("Workflow initialized. You can now make requests from the main UI.")
                st.rerun()
            except Exception as e:
                st.error(f"Workflow init error: {e}")

# Main layout: two columns
col_main, col_side = st.columns([2, 1])

with col_main:
    st.subheader("Workflow Progress")
    steps = [
        ("access_database", "1. Access Database"),
        ("get_user_input", "2. Get User Input"),
        ("understand_intent", "3. Understand Intent"),
        ("ask_clarification", "4. Candidate Selection"),
        ("identify_rule", "5. Identify Rule"),
        ("generate_updated_sql", "6. Generate Updated SQL"),
        ("run_before_after", "7. Before/After Analysis"),
        ("get_confirmation", "8. Get Confirmation"),
        ("execute_update", "9. Execute Update"),
        ("show_results", "10. Show Results")
    ]
    cur = st.session_state.workflow_state.get("current_step", "access_database")
    for sid, name in steps:
        cls = "workflow-step active-step" if sid == cur else "workflow-step"
        st.markdown(f'<div class="{cls}">{name}</div>', unsafe_allow_html=True)

    st.subheader("Conversation")
    for m in st.session_state.workflow_state.get("messages", []):
        if isinstance(m, HumanMessage):
            st.markdown(f'<div class="user-msg"><strong>You:</strong> {m.content}</div>', unsafe_allow_html=True)
        else:
            c = m.content
            if "clarification" in c.lower() or "choose" in c.lower() or "please pick" in c.lower():
                st.markdown(f'<div class="clarify-msg"><strong>Agent:</strong> {c}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="agent-msg"><strong>Agent:</strong> {c}</div>', unsafe_allow_html=True)

    # Branch by current step to show appropriate UI input widgets
    cur = st.session_state.workflow_state.get("current_step", "access_database")

    if cur == "get_user_input":
        st.subheader("Enter your rule change (natural language)")
        user_input = st.chat_input("e.g., 'Change high value threshold to 100000' or 'Add Central region to allowed regions'")
        if user_input:
            st.session_state.workflow_state["user_query"] = user_input
            st.session_state.workflow_state["messages"].append(HumanMessage(content=user_input))
            try:
                st.session_state.workflow_state = st.session_state.workflow.graph.invoke(st.session_state.workflow_state)
                st.rerun()
            except Exception as e:
                st.error(f"Workflow invocation error: {e}")

    elif cur == "ask_clarification":
        st.subheader("Select which rule you meant")
        st.info("Multiple candidate rules were found. Pick the correct one to proceed.")
        candidates = st.session_state.workflow_state.get("candidate_rules", [])
        if not candidates:
            st.info("No candidates available. Click 'Retry identification' to try again.")
            if st.button("Retry identification"):
                st.session_state.workflow_state["current_step"] = "identify_rule"
                st.session_state.workflow_state = st.session_state.workflow.graph.invoke(st.session_state.workflow_state)
                st.rerun()
        else:
            for i, c in enumerate(candidates, start=1):
                st.markdown(f"**Option {i} (score: {c['score']:.2f})**")
                st.markdown(f"<span class='chip'>Dashboard: {c['DASHBOARD_NAME']}</span> <span class='chip'>View: {c['VIEW_NAME']}</span> <span class='chip'>Attr: {c['ATTRIBUTE_CODE']}</span>", unsafe_allow_html=True)
                st.caption(c.get("ATTRIBUTE_DESC", ""))
                st.caption(f"Current Value: {c.get('ATTRIBUTE_VALUE', '')}")
                sel_key = f"{c['DASHBOARD_NAME']}|||{c['VIEW_NAME']}|||{c['ATTRIBUTE_CODE']}"
                if st.button(f"Use this rule → {c['ATTRIBUTE_CODE']}", key=f"pick_{i}"):
                    st.session_state.workflow_state["selected_rule_key"] = sel_key
                    st.session_state.workflow_state["current_step"] = "identify_rule"
                    st.session_state.workflow_state = st.session_state.workflow.graph.invoke(st.session_state.workflow_state)
                    st.session_state.workflow_state["current_step"] = "generate_updated_sql"
                    st.session_state.workflow_state = st.session_state.workflow.graph.invoke(st.session_state.workflow_state)
                    st.rerun()

    elif cur == "get_confirmation":
        st.subheader("Confirmation")
        st.info("Review preview and confirm to apply changes to RULE_MANAGER (both ATTRIBUTE_VALUE and SQL_QUERY).")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ Confirm & Execute"):
                st.session_state.workflow_state["confirmation_received"] = True
                st.session_state.workflow_state = st.session_state.workflow.graph.invoke(st.session_state.workflow_state)
                st.rerun()
        with c2:
            if st.button("❌ Cancel"):
                st.session_state.workflow_state["current_step"] = "get_user_input"
                st.session_state.workflow_state["user_query"] = ""
                st.session_state.workflow_state["candidate_rules"] = []
                st.session_state.workflow_state["selected_rule_key"] = None
                st.session_state.workflow_state["messages"].append(AIMessage(content="Operation cancelled by user."))
                st.rerun()

    elif cur == "show_results":
        st.subheader("Completed")
        res = st.session_state.workflow_state.get("execution_result") or st.session_state.workflow_state.get("error_message", "")
        if res:
            if "Success" in res or "Successfully" in res:
                st.success(res)
            else:
                st.info(res)
        if st.button("Start New Request"):
            keep_conn = st.session_state.workflow_state.get("snowflake_connected", False)
            all_rules = st.session_state.workflow_state.get("all_rules")
            st.session_state.workflow_state = {
                "messages": [],
                "current_step": "get_user_input" if keep_conn else "access_database",
                "user_query": "",
                "understood_intent": "",
                "needs_clarification": False,
                "clarification_questions": [],
                "candidate_rules": [],
                "selected_rule_key": None,
                "identified_rule": {},
                "generated_sql": "",
                "original_sql_query": "",
                "updated_sql_query": "",
                "before_results": None,
                "after_results": None,
                "preview_data": None,
                "confirmation_received": False,
                "execution_result": "",
                "error_message": "",
                "snowflake_connected": keep_conn,
                "all_rules": all_rules,
                "rule_columns": [],
                "sales_columns": []
            }
            st.rerun()

with col_side:
    st.subheader("Preview & Debug")

    if st.session_state.workflow_state.get("error_message"):
        st.markdown(f'<div class="err"><strong>Error:</strong> {st.session_state.workflow_state["error_message"]}</div>', unsafe_allow_html=True)

    before_df = st.session_state.workflow_state.get("before_results")
    after_df = st.session_state.workflow_state.get("after_results")
    if before_df is not None or after_df is not None:
        st.markdown("### Before / After")
        cb, ca = st.columns(2)
        with cb:
            st.markdown("**Before (current)**")
            if isinstance(before_df, pd.DataFrame) and not before_df.empty:
                st.dataframe(before_df, use_container_width=True, height=220)
                st.caption(f"Rows: {len(before_df)}")
            else:
                st.info("No before results")
        with ca:
            st.markdown("**After (proposed)**")
            if isinstance(after_df, pd.DataFrame) and not after_df.empty:
                st.dataframe(after_df, use_container_width=True, height=220)
                st.caption(f"Rows: {len(after_df)}")
            else:
                st.info("No after results")

    preview = st.session_state.workflow_state.get("preview_data")
    if isinstance(preview, pd.DataFrame) and not preview.empty:
        st.markdown("### Rule Change Preview")
        st.dataframe(preview, use_container_width=True)

    orig_sql = st.session_state.workflow_state.get("original_sql_query")
    updated_sql = st.session_state.workflow_state.get("updated_sql_query")
    if orig_sql or updated_sql:
        st.markdown("### SQL")
        if orig_sql:
            st.markdown("**Original SQL**")
            st.code(orig_sql, language="sql")
        if updated_sql:
            st.markdown("**Updated SQL (preview)**")
            st.code(updated_sql, language="sql")

    rules_snapshot = st.session_state.workflow_state.get("all_rules")
    if isinstance(rules_snapshot, pd.DataFrame) and not rules_snapshot.empty:
        st.markdown("### Loaded RULE_MANAGER (snapshot)")
        st.dataframe(rules_snapshot, use_container_width=True, height=250)

    st.markdown("---")
    if st.button("Refresh RULE_MANAGER Snapshot") and "workflow" in st.session_state:
        try:
            sm = st.session_state.workflow
            if sm:
                new_rules = sm.sf.execute_query(f"SELECT * FROM {RULE_TABLE} LIMIT 10000")
                st.session_state.workflow_state["all_rules"] = new_rules
                st.success("Snapshot refreshed")
                st.rerun()
            else:
                st.error("Workflow not initialized in session. Use the sidebar to initialize.")
        except Exception as e:
            st.error(f"Refresh error: {e}")

# End of file
