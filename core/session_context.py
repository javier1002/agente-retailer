from __future__ import annotations
from typing import Any
import time
_tool_trace: list[dict] = []
_session_customer: dict | None = None

def add_tool_trace(tool_name: str, tool_data: Any, output_data: Any) -> None:
    """Registra cada llamada a fuente externa."""
    global _tool_trace
    _tool_trace.append({
        "tool_name": tool_name,
        "tool_input": tool_data,
        "tool_output": output_data,
        "timestamp": time.time()
    })

def set_session_customer(customer_id: int, display_name: str) -> None:
    """Registra la identidad del cliente autenticado tras confirmar en base de datos."""
    global _session_customer
    _session_customer = {
        "customer_id": customer_id,
        "display_name": display_name,
        "verified_at": time.time(),
    }
    

def reset_session()-> None:
    """para limpiar el historial de conversación,  garantiza que cada llamada a create_agent() devuelve una instancia sin
estado compartido con instancias anteriores."""
    global _tool_trace, _session_customer
    _tool_trace = []
    _session_customer = None

def get_tool_trace()-> list[dict]:
    """muestra las trazas de las herramientas usadas en la sesión actual"""
    return list(_tool_trace)


def get_tool_trace_length()-> int:
    """numero total de herramientas usadas en la sesión actual"""
    return len(_tool_trace)

def get_tool_trace_since(index: int) -> list[dict]:
    """devuelve las trazas de las herramientas usadas en la sesión actual desde un índice específico"""
    return list(_tool_trace[index:])

#Helpers para el agent.py
def get_session_customer() -> dict | None:
    """devuelve la información del cliente autenticado en la sesión actual, o None si no hay cliente autenticado"""
    return _session_customer

def is_authenticated() -> bool:
    """indica si hay un cliente autenticado en la sesión actual"""
    return _session_customer is not None