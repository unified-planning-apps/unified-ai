"""Aggregated router for the field operations module (mounted under /api/v1/field)."""
from fastapi import APIRouter

from . import agent_portal, api_agents, api_alerts, api_content, api_field_reports

router = APIRouter()
router.include_router(api_agents.router)
router.include_router(api_field_reports.router)
router.include_router(api_alerts.router)
router.include_router(api_content.router)
router.include_router(agent_portal.router)
