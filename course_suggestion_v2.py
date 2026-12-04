import json
import os
from openai import AzureOpenAI
from typing import List, Dict, Any
 
# --- Azure OpenAI Client ---
 
 
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT_40"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION_4O", "2024-12-01-preview")
)
 
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_4O_DEPLOYMENT", "gpt-4o-aiteam")
 
def extract_profile_from_responses(responses: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Uses GPT-4o to convert raw questionnaire responses into a
    structured user profile (domain, skills, interests, weak_areas).
    """
    text_responses = "\n".join([f"Q: {r['question']}\nA: {r['answer']}" for r in responses])
   
    system_prompt = """Analyze the student's career assessment and output a structured JSON profile.
Be specific and extract keywords that can be used for searching technical documentation or course catalogs.
 
Identify:
- "domain": The primary technical or business field (e.g., "Cloud Computing", "Artificial Intelligence", "Digital Marketing", "Software Engineering").
- "skills": A list of specific technical skills or tools mentioned (e.g., "Python", "React", "Azure", "Excel").
- "interests": A list of desired career paths or technology areas they want to explore.
- "weak_areas": Specific topics or concepts they find challenging.
- "expertise_level": Categorize as one of [beginner, junior, mid, senior] based on their self-rating or experience described.
"""
 
    try:
        completion = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text_responses},
            ],
            response_format={ "type": "json_object" }
        )
        profile = json.loads(completion.choices[0].message.content)
        return profile
    except Exception as e:
        print(f"Profile extraction error: {e}")
        return {
            "domain": "General",
            "skills": [],
            "interests": [],
            "weak_areas": [],
            "expertise_level": "beginner"
        }
 
def suggest_courses_v2(user_profile: Dict[str, Any], available_courses: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Advanced Recommendation Engine:
    1. Dynamic Domain Detection (from profile).
    2. Weighted Scoring (Domain match, Weak areas, Skill gaps, Trending).
    3. Bucketing (2 Foundational, 3 Intermediate, 2 Advanced, 2 Trending).
    4. LLM-based Reasoning.
    """
   
    user_domain = user_profile.get("domain", "General").lower()
    user_weak_areas = [wa.lower() for wa in user_profile.get("weak_areas", [])]
    user_skills = [s.lower() for s in user_profile.get("skills", [])]
    user_interests = [i.lower() for i in user_profile.get("interests", [])]
    completed_courses = {c.lower() for c in user_profile.get("completed_courses", [])}
 
    scored_courses = []
 
    for course in available_courses:
        course_id = course.get("courseId", "")
        # Skip if already completed
        if course_id.lower() in completed_courses:
            continue
 
        course_domain = course.get("domain", course.get("category", "General")).lower()
        course_level = course.get("difficulty_level", course.get("level", "beginner")).lower()
        course_tags = [t.lower() for t in course.get("tags", [])]
        trending_score = float(course.get("trending_score", 0))
 
        # --- Weighted Scoring Logic ---
        score = 0
       
        # 1. Domain Match (Weight: 40)
        if course_domain == user_domain:
            score += 40
        elif any(domain_part in user_domain for domain_part in course_domain.split()):
            score += 20 # Partial match
 
        # 2. Weak Area Alignment (Weight: 30)
        wa_matches = set(course_tags).intersection(set(user_weak_areas))
        if wa_matches:
            score += min(30, len(wa_matches) * 10)
 
        # 3. Skill Gap / Interest Match (Weight: 20)
        skill_matches = set(course_tags).intersection(set(user_interests))
        if skill_matches:
            score += min(15, len(skill_matches) * 5)
       
        # Penalty for lacking prerequisites? (Skipped for now as they might be Foundation courses)
       
        # 4. Trending Factor (Weight: 10)
        score += (trending_score / 10.0) * 10
 
        scored_courses.append({
            "course": course,
            "total_score": score,
            "level": course_level,
            "is_trending": trending_score > 7
        })
 
    # Sort by score for bucketing
    scored_courses.sort(key=lambda x: x["total_score"], reverse=True)
 
    # --- Bucketing Logic ---
    final_selection = []
   
    def get_bucket(level=None, is_trending=False, limit=0):
        selected = []
        for item in scored_courses:
            if item in final_selection: continue
           
            match = True
            if level and item["level"] != level: match = False
            if is_trending and not item["is_trending"]: match = False
           
            if match:
                selected.append(item)
                if len(selected) >= limit: break
        return selected
 
    # 1. Foundational (2 courses)
    final_selection.extend(get_bucket(level="beginner", limit=2))
    # 2. Intermediate (3 courses) - matching level or fallback
    final_selection.extend(get_bucket(level="intermediate", limit=3))
    # 3. Advanced (2 courses)
    final_selection.extend(get_bucket(level="advanced", limit=2))
    # 4. Trending (2 courses)
    final_selection.extend(get_bucket(is_trending=True, limit=2))
 
    # Fallback: if buckets aren't full, fill with top remaining
    if len(final_selection) < 5:
        remaining_needed = 9 - len(final_selection)
        for item in scored_courses:
            if item not in final_selection:
                final_selection.append(item)
                if len(final_selection) >= 9: break
 
    # --- LLM for Reasoning ---
    # Prepare data for LLM
    recommendations_for_llm = []
    for item in final_selection:
        recommendations_for_llm.append({
            "title": item["course"].get("courseName", item["course"].get("title")),
            "level": item["level"],
            "tags": item["course"].get("tags", []),
            "score": item["total_score"]
        })
 
    system_prompt = f"""You are an advanced career coach. Based on the user's profile and the selected courses, provide a 1-sentence reason for each recommendation.
User Profile:
- Domain: {user_profile.get('domain')}
- Skills: {', '.join(user_profile.get('skills', []))}
- Interests: {', '.join(user_profile.get('interests', []))}
- Weak Areas: {', '.join(user_profile.get('weak_areas', []))}
 
Format the output as a JSON object where the keys are the course titles and the values are the 1-sentence reasons.
Reason should mention specifically how it helps bridge a gap or aligns with interests."""
 
    try:
        completion = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(recommendations_for_llm)},
            ],
            response_format={ "type": "json_object" }
        )
        reasons_map = json.loads(completion.choices[0].message.content)
    except Exception as e:
        print(f"Reasoning error: {e}")
        reasons_map = {}
 
    # Final Assembly
    result = []
    for item in final_selection:
        title = item["course"].get("courseName", item["course"].get("title"))
        course_id = item["course"].get("courseId", "")
        result.append({
            "courseId": course_id,
            "courseName": title,
            "level": item["level"],
            "reason": reasons_map.get(title, f"Aligned with your {user_domain} goals and weak areas."),
            "relevanceScore": round(item["total_score"], 2)
        })
 
    return {"recommended_courses": result}
 
 