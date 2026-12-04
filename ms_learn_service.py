"""
Microsoft Learn Integration Service
====================================
This module provides functionality to:
1. Fetch course catalog from Microsoft Learn Catalog API
2. Extract content from Microsoft Learn pages for quiz generation
3. Process and prepare course content for LLM-based quiz generation
"""

import os
import re
import json
import requests
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from bs4 import BeautifulSoup
import asyncio
import aiohttp
from urllib.parse import urljoin, urlparse

# Microsoft Learn API Configuration
MS_LEARN_CATALOG_API = "https://learn.microsoft.com/api/catalog/"
MS_LEARN_BASE_URL = "https://learn.microsoft.com"

# Predefined Microsoft courses for EduLearn
EDULEARN_COURSES = {
    "AZ-900": {
        "name": "Microsoft Azure Fundamentals",
        "category": "Cloud & Core Azure",
        "plan_url": "https://learn.microsoft.com/en-us/plans/z60ofdtmmqrdd8",
        "learner_group_id": "01fc652e-1ffe-4a48-8b20-fd242c4be3be",
        "certification_uid": "certification.azure-fundamentals"
    },
    "AZ-104": {
        "name": "Microsoft Azure Administrator",
        "category": "Cloud & Core Azure",
        "plan_url": "https://learn.microsoft.com/en-us/plans/q840hqtg052e10",
        "learner_group_id": "06c179d4-086f-4e70-a87c-f77ad427d3a9",
        "certification_uid": "certification.azure-administrator"
    },
    "AI-900": {
        "name": "Microsoft Azure AI Fundamentals",
        "category": "AI & Data",
        "plan_url": "https://learn.microsoft.com/en-us/plans/ypxwbetx410yo",
        "learner_group_id": "1cc7a3b5-10f1-4d9d-a195-16dba3aeef8f",
        "certification_uid": "certification.azure-ai-fundamentals"
    },
    "AI-102": {
        "name": "Microsoft Azure AI Engineer Associate",
        "category": "AI & Data",
        "plan_url": "https://learn.microsoft.com/en-us/plans/7q3ys8t81xew64",
        "learner_group_id": "b9f7de2d-93c1-4a90-8ecd-5312a6c279e7",
        "certification_uid": "certification.azure-ai-engineer"
    },
    "DP-900": {
        "name": "Microsoft Azure Data Fundamentals",
        "category": "AI & Data",
        "plan_url": "https://learn.microsoft.com/en-us/plans/g2ophrxp0dne4z",
        "learner_group_id": "b1107d12-647d-4d03-a60f-bf15a9487f8b",
        "certification_uid": "certification.azure-data-fundamentals"
    },
    "DP-700": {
        "name": "Implement data engineering solutions using Microsoft Fabric",
        "category": "AI & Data",
        "plan_url": "https://learn.microsoft.com/en-us/plans/86ryfztr5mj44m",
        "learner_group_id": "bdc5b1d2-cc36-41ee-b199-1eadd290908a",
        "certification_uid": None  # New certification
    },
    "PL-300": {
        "name": "Microsoft Power BI Data Analyst Associate",
        "category": "AI & Data",
        "plan_url": "https://learn.microsoft.com/en-us/plans/ewmqsoto67nrdp",
        "learner_group_id": "4803c23e-323d-42ad-8c08-1c21965dc330",
        "certification_uid": "certification.power-bi-data-analyst-associate"
    },
    "SC-900": {
        "name": "Microsoft Security, Compliance, and Identity Fundamentals",
        "category": "Security & Low-Code",
        "plan_url": "https://learn.microsoft.com/en-us/plans/ewmqsot4expqgn",
        "learner_group_id": "312e57ac-db22-4154-9849-51bd1df6784f",
        "certification_uid": "certification.security-compliance-and-identity-fundamentals"
    },
    "PL-900": {
        "name": "Microsoft Power Platform Fundamentals",
        "category": "Security & Low-Code",
        "plan_url": "https://learn.microsoft.com/en-us/plans/xj8ptpt3q8qoxk",
        "learner_group_id": "e6420786-748d-481a-aca6-ec6048c25a87",
        "certification_uid": "certification.power-platform-fundamentals"
    }
}


@dataclass
class ModuleContent:
    """Represents content extracted from a Microsoft Learn module"""
    module_uid: str
    title: str
    summary: str
    content_text: str
    units: List[Dict[str, str]]
    duration_minutes: int
    level: str
    products: List[str]


@dataclass
class CourseContent:
    """Represents aggregated content for a course/certification"""
    course_id: str
    course_name: str
    category: str
    modules: List[ModuleContent]
    total_content: str
    total_duration_minutes: int


class MicrosoftLearnService:
    """Service class for interacting with Microsoft Learn"""
    
    def __init__(self):
        self.catalog_cache = None
        self.session = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session"""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                headers={
                    "User-Agent": "EduLearn/1.0 (Educational Platform)",
                    "Accept": "application/json, text/html"
                }
            )
        return self.session
    
    async def close(self):
        """Close the session"""
        if self.session and not self.session.closed:
            await self.session.close()
    
    def fetch_catalog(self) -> Dict[str, Any]:
        """
        Fetch the full Microsoft Learn catalog.
        Returns modules, learning paths, certifications, etc.
        """
        try:
            print("Fetching Microsoft Learn catalog...")
            response = requests.get(MS_LEARN_CATALOG_API, timeout=60)
            response.raise_for_status()
            self.catalog_cache = response.json()
            print(f"Catalog fetched: {len(self.catalog_cache.get('modules', []))} modules, "
                  f"{len(self.catalog_cache.get('learningPaths', []))} learning paths")
            return self.catalog_cache
        except requests.RequestException as e:
            print(f"Error fetching catalog: {e}")
            raise Exception(f"Failed to fetch Microsoft Learn catalog: {str(e)}")
    
    def get_certification_learning_paths(self, certification_uid: str) -> List[Dict]:
        """
        Get all learning paths associated with a certification.
        """
        if not self.catalog_cache:
            self.fetch_catalog()
        
        certifications = self.catalog_cache.get("certifications", [])
        target_cert = None
        
        for cert in certifications:
            if cert.get("uid") == certification_uid:
                target_cert = cert
                break
        
        if not target_cert:
            print(f"Certification {certification_uid} not found in catalog")
            return []
        
        # Get associated learning paths
        learning_path_uids = target_cert.get("learning_paths", [])
        learning_paths = self.catalog_cache.get("learningPaths", [])
        
        result = []
        for lp in learning_paths:
            if lp.get("uid") in learning_path_uids:
                result.append(lp)
        
        return result
    
    def get_learning_path_modules(self, learning_path_uid: str) -> List[Dict]:
        """
        Get all modules in a learning path.
        """
        if not self.catalog_cache:
            self.fetch_catalog()
        
        learning_paths = self.catalog_cache.get("learningPaths", [])
        target_lp = None
        
        for lp in learning_paths:
            if lp.get("uid") == learning_path_uid:
                target_lp = lp
                break
        
        if not target_lp:
            print(f"Learning path {learning_path_uid} not found")
            return []
        
        # Get modules
        module_uids = target_lp.get("modules", [])
        all_modules = self.catalog_cache.get("modules", [])
        
        result = []
        for module in all_modules:
            if module.get("uid") in module_uids:
                result.append(module)
        
        return result
    
    def get_module_units(self, module_uid: str) -> List[Dict]:
        """
        Get all units in a module.
        """
        if not self.catalog_cache:
            self.fetch_catalog()
        
        units = self.catalog_cache.get("units", [])
        modules = self.catalog_cache.get("modules", [])
        
        # Find the target module
        target_module = None
        for module in modules:
            if module.get("uid") == module_uid:
                target_module = module
                break
        
        if not target_module:
            return []
        
        # Get units for this module
        unit_uids = target_module.get("units", [])
        result = []
        for unit in units:
            if unit.get("uid") in unit_uids:
                result.append(unit)
        
        return result
    
    async def scrape_module_content(self, module_url: str) -> str:
        """
        Scrape content from a Microsoft Learn module page.
        Extracts main educational content text.
        """
        try:
            session = await self._get_session()
            async with session.get(module_url) as response:
                if response.status != 200:
                    print(f"Failed to fetch {module_url}: {response.status}")
                    return ""
                
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.decompose()
                
                # Find main content area
                main_content = soup.find('main') or soup.find('article') or soup.find('div', class_='content')
                
                if main_content:
                    # Extract text content
                    text = main_content.get_text(separator='\n', strip=True)
                    # Clean up text
                    text = re.sub(r'\n+', '\n', text)
                    text = re.sub(r' +', ' ', text)
                    return text.strip()
                
                return ""
        except Exception as e:
            print(f"Error scraping {module_url}: {e}")
            return ""
    
    async def scrape_unit_content(self, unit_url: str) -> str:
        """
        Scrape content from a Microsoft Learn unit page.
        """
        return await self.scrape_module_content(unit_url)
    
    def search_modules_by_products(self, products: List[str]) -> List[Dict]:
        """
        Search modules by product names (e.g., ["azure", "power-bi"])
        """
        if not self.catalog_cache:
            self.fetch_catalog()
        
        modules = self.catalog_cache.get("modules", [])
        result = []
        
        products_lower = [p.lower() for p in products]
        
        for module in modules:
            module_products = [p.lower() for p in module.get("products", [])]
            if any(prod in module_products for prod in products_lower):
                result.append(module)
        
        return result
    
    def search_catalog(self, query: str, limit: int = 30) -> List[Dict]:
        """
        Search the full Microsoft Learn catalog by keyword query.
        Splits query into tokens and matches more flexibly.
        """
        if not self.catalog_cache:
            try:
                self.fetch_catalog()
            except Exception as e:
                print(f"Catalog search error: {e}")
                return []
        
        results = []
        query_tokens = [q.lower().strip() for q in query.split() if len(q) > 2]
        
        if not query_tokens:
            return []

        def get_match_score(item):
            score = 0
            title = item.get("title", "").lower()
            summary = item.get("summary", "").lower()
            products = [p.lower() for p in item.get("products", [])]
            
            for token in query_tokens:
                if token in title: score += 10
                if token in summary: score += 5
                if any(token in p for p in products): score += 7
            return score

        # Score certifications
        cert_matches = []
        for cert in self.catalog_cache.get("certifications", []):
            score = get_match_score(cert)
            if score > 0:
                cert_matches.append({
                    "data": {
                        "courseId": cert.get("uid"),
                        "courseName": cert.get("title"),
                        "category": "Certification",
                        "description": cert.get("summary"),
                        "tags": cert.get("products", []),
                        "level": "intermediate",
                        "source": "microsoft_learn"
                    },
                    "score": score
                })
        
        # Sort certs by score
        cert_matches.sort(key=lambda x: x["score"], reverse=True)
        results.extend([c["data"] for c in cert_matches])

        # Then learning paths if we need more
        if len(results) < limit:
            lp_matches = []
            for lp in self.catalog_cache.get("learningPaths", []):
                score = get_match_score(lp)
                if score > 0:
                    lp_matches.append({
                        "data": {
                            "courseId": lp.get("uid"),
                            "courseName": lp.get("title"),
                            "category": "Learning Path",
                            "description": lp.get("summary"),
                            "tags": lp.get("products", []),
                            "level": lp.get("levels", ["beginner"])[0] if lp.get("levels") else "beginner",
                            "source": "microsoft_learn"
                        },
                        "score": score
                    })
            
            lp_matches.sort(key=lambda x: x["score"], reverse=True)
            results.extend([l["data"] for l in lp_matches[:limit-len(results)]])

        return results[:limit]

    def get_edulearn_courses(self) -> List[Dict]:
        """
        Get all predefined EduLearn courses with their details.
        """
        courses = []
        for course_id, details in EDULEARN_COURSES.items():
            courses.append({
                "courseId": course_id,
                "courseName": details["name"],
                "category": details["category"],
                "planUrl": details["plan_url"],
                "learnerGroupId": details["learner_group_id"],
                "certificationUid": details.get("certification_uid")
            })
        return courses
    
    def get_course_by_id(self, course_id: str) -> Optional[Dict]:
        """
        Get a specific course by its ID (e.g., "AZ-900")
        """
        if course_id in EDULEARN_COURSES:
            details = EDULEARN_COURSES[course_id]
            return {
                "courseId": course_id,
                "courseName": details["name"],
                "category": details["category"],
                "planUrl": details["plan_url"],
                "learnerGroupId": details["learner_group_id"],
                "certificationUid": details.get("certification_uid")
            }
        return None
    
    async def fetch_course_content_for_quiz(self, course_id: str, max_modules: int = 10) -> CourseContent:
        """
        Fetch and aggregate course content suitable for quiz generation.
        
        Args:
            course_id: The course identifier (e.g., "AZ-900")
            max_modules: Maximum number of modules to scrape
            
        Returns:
            CourseContent object with aggregated content
        """
        course = self.get_course_by_id(course_id)
        if not course:
            raise ValueError(f"Course {course_id} not found")
        
        print(f"[MS Learn] Fetching content for course: {course_id} ({course['courseName']})")
        
        # Fetch catalog if not already cached
        if not self.catalog_cache:
            self.fetch_catalog()
        
        modules_content = []
        total_content_parts = []
        total_duration = 0
        
        # Get modules for this certification
        cert_uid = course.get("certificationUid")
        print(f"[MS Learn] Certification UID: {cert_uid}")
        
        modules_to_process = []
        
        if cert_uid:
            learning_paths = self.get_certification_learning_paths(cert_uid)
            print(f"[MS Learn] Found {len(learning_paths)} learning paths")
            
            for lp in learning_paths:
                if len(modules_to_process) >= max_modules:
                    break
                lp_modules = self.get_learning_path_modules(lp.get("uid", ""))
                print(f"[MS Learn] Learning path '{lp.get('title', '')}' has {len(lp_modules)} modules")
                modules_to_process.extend(lp_modules)
        
        # Fallback: if no modules found via learning paths, search by product
        if not modules_to_process:
            print(f"[MS Learn] No modules found via learning paths, trying product search...")
            # Search for modules related to the course based on common products
            product_map = {
                "AZ-900": ["azure"],
                "AZ-104": ["azure"],
                "AI-900": ["azure", "ai-services"],
                "AI-102": ["azure", "ai-services", "cognitive-services"],
                "DP-900": ["azure", "azure-sql"],
                "DP-700": ["fabric", "power-bi"],
                "PL-300": ["power-bi"],
                "SC-900": ["azure", "entra-id"],
                "PL-900": ["power-platform", "power-apps"]
            }
            products = product_map.get(course_id.upper(), ["azure"])
            modules_to_process = self.search_modules_by_products(products)[:max_modules]
            print(f"[MS Learn] Found {len(modules_to_process)} modules via product search")
        
        # Process modules
        module_count = 0
        for module in modules_to_process[:max_modules]:
            if module_count >= max_modules:
                break
            
            module_url = module.get("url", "")
            module_title = module.get("title", "")
            module_summary = module.get("summary", "")
            
            print(f"[MS Learn] Processing module {module_count + 1}: {module_title}")
            
            content = ""
            if module_url:
                # Try to scrape module content
                try:
                    content = await self.scrape_module_content(module_url)
                except Exception as e:
                    print(f"[MS Learn] Error scraping {module_url}: {e}")
            
            # Fallback to using summary + unit titles if scraping failed
            if not content or len(content) < 100:
                print(f"[MS Learn] Using summary fallback for module: {module_title}")
                units = self.get_module_units(module.get("uid", ""))
                unit_titles = [u.get("title", "") for u in units if u.get("title")]
                content = f"{module_summary}\n\nTopics covered: {', '.join(unit_titles)}" if unit_titles else module_summary
            
            if content and len(content) >= 50:
                units = self.get_module_units(module.get("uid", ""))
                unit_data = [{"uid": u.get("uid"), "title": u.get("title", "")} for u in units]
                
                module_content = ModuleContent(
                    module_uid=module.get("uid", ""),
                    title=module_title,
                    summary=module_summary,
                    content_text=content,
                    units=unit_data,
                    duration_minutes=module.get("duration_in_minutes", 0),
                    level=module.get("levels", ["beginner"])[0] if module.get("levels") else "beginner",
                    products=module.get("products", [])
                )
                
                modules_content.append(module_content)
                total_content_parts.append(f"## {module_title}\n{content}")
                total_duration += module.get("duration_in_minutes", 0)
                module_count += 1
                print(f"[MS Learn] Added module {module_count}: {module_title} ({len(content)} chars)")
        
        print(f"[MS Learn] Total modules processed: {len(modules_content)}")
        print(f"[MS Learn] Total content length: {len(''.join(total_content_parts))} chars")
        
        if not modules_content:
            raise ValueError(f"No content found for course {course_id}")
        
        return CourseContent(
            course_id=course_id,
            course_name=course["courseName"],
            category=course["category"],
            modules=modules_content,
            total_content="\n\n".join(total_content_parts),
            total_duration_minutes=total_duration
        )
    
    def prepare_content_for_quiz_generation(self, course_content: CourseContent, max_words: int = 15000) -> str:
        """
        Prepare course content for LLM quiz generation.
        Truncates to max_words while preserving sentence boundaries.
        
        Args:
            course_content: The CourseContent object
            max_words: Maximum words to include
            
        Returns:
            Formatted string suitable for quiz generation
        """
        content = course_content.total_content
        words = content.split()
        
        if len(words) <= max_words:
            return content
        
        # Truncate to max words, finding last sentence boundary
        truncated = " ".join(words[:max_words])
        last_period = truncated.rfind('.')
        if last_period > 0:
            truncated = truncated[:last_period + 1]
        
        return truncated


# Singleton instance
_service_instance = None

def get_ms_learn_service() -> MicrosoftLearnService:
    """Get the singleton MicrosoftLearnService instance"""
    global _service_instance
    if _service_instance is None:
        _service_instance = MicrosoftLearnService()
    return _service_instance


# Convenience functions for direct use
def get_all_courses() -> List[Dict]:
    """Get all EduLearn courses"""
    return get_ms_learn_service().get_edulearn_courses()

def get_course(course_id: str) -> Optional[Dict]:
    """Get a specific course by ID"""
    return get_ms_learn_service().get_course_by_id(course_id)

async def fetch_course_content(course_id: str, max_modules: int = 10) -> Dict:
    """Fetch course content for quiz generation"""
    service = get_ms_learn_service()
    try:
        content = await service.fetch_course_content_for_quiz(course_id, max_modules)
        return asdict(content)
    finally:
        await service.close()
