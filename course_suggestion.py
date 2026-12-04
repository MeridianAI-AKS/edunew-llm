"""
─────────────────────────────────────────────────────────
 Course Suggestion Engine (AI)
 Uses GPT-4o to analyze a student's career assessment
 responses and recommend the most relevant Microsoft
 Learn courses from the available pool.
─────────────────────────────────────────────────────────
"""

import json
import os
from openai import AzureOpenAI

# ── Azure OpenAI Client ──────────────────────────────────
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT_40"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION_4O", "2024-12-01-preview")
) 

DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_4O_DEPLOYMENT", "gpt-4o-aiteam")

if not os.getenv("AZURE_OPENAI_API_KEY"):
    print("[CourseSuggestion] WARNING: AZURE_OPENAI_API_KEY is not set. Course suggestions will fail.")


def suggest_courses(responses: list[dict], available_courses: list[dict]) -> list[dict]:
    """
    Analyze a student's career assessment responses and rank
    the available Microsoft Learn courses by relevance.

    Args:
        responses: List of { questionId, question, answer }
        available_courses: List of { courseId, courseName, category,
                                      description, tags, level }

    Returns:
        List of { courseId, courseName, relevanceScore, reason }
        sorted by relevanceScore descending.
    """

    # ── Build the student profile summary ────────────────
    student_profile = "\n".join(
        [f"Q: {r['question']}\nA: {r['answer']}" for r in responses]
    )

    # ── Build course catalog summary ─────────────────────
    course_catalog = "\n".join(
        [
            f"- {c['courseId']}: {c['courseName']} | "
            f"Category: {c.get('category', 'N/A')} | "
            f"Level: {c.get('level', 'N/A')} | "
            f"Tags: {', '.join(c.get('tags', []))} | "
            f"Description: {c.get('description', 'N/A')}"
            for c in available_courses
        ]
    )

    # ── System prompt ────────────────────────────────────
    system_prompt = """You are an expert career counselor and Microsoft certification advisor. 
Your job is to analyze a student's career interests, background, and goals, 
then recommend the most relevant Microsoft Learn certification courses from the available catalog.

You MUST respond with a valid JSON array only. No extra text, no markdown fences.

Each item in the array must have:
- "courseId": The course identifier (e.g. "AZ-900")
- "courseName": The full course name
- "relevanceScore": An integer from 0-100 indicating how relevant this course is to the student
- "reason": A 1-2 sentence explanation of why this course suits the student

Rules:
1. Rank ALL available courses (include every course from the catalog)
2. Score courses honestly — only truly relevant ones should get high scores
3. Consider the student's experience level when recommending
4. Beginners should be recommended fundamental courses (level: beginner) first
5. Sort the output array by relevanceScore descending
"""

    # ── User prompt ──────────────────────────────────────
    user_prompt = f"""## Student Career Assessment

{student_profile}

## Available Microsoft Learn Courses

{course_catalog}

Based on the student's responses above, rank ALL the courses by relevance and provide your recommendations as a JSON array."""

    # ── Call GPT-4o ──────────────────────────────────────
    try:
        completion = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,  # Low temperature for consistent ranking
            max_tokens=4096,
        )

        raw_response = completion.choices[0].message.content.strip()

        # ── Parse the JSON response ──────────────────────
        # Handle potential markdown code fences
        if raw_response.startswith("```"):
            # Remove ```json and ``` markers
            raw_response = raw_response.split("\n", 1)[1]  # Remove first line
            raw_response = raw_response.rsplit("```", 1)[0]  # Remove last ```

        suggestions = json.loads(raw_response)

        # ── Validate and clean the response ──────────────
        valid_course_ids = {c["courseId"] for c in available_courses}
        validated = []
        for s in suggestions:
            if s.get("courseId") in valid_course_ids:
                validated.append(
                    {
                        "courseId": s["courseId"],
                        "courseName": s.get("courseName", s["courseId"]),
                        "relevanceScore": min(100, max(0, int(s.get("relevanceScore", 0)))),
                        "reason": s.get("reason", "Recommended based on your profile."),
                    }
                )

        # Sort by relevance score descending
        validated.sort(key=lambda x: x["relevanceScore"], reverse=True)

        return validated

    except json.JSONDecodeError as e:
        print(f"[CourseSuggestion] JSON parse error: {e}")
        print(f"[CourseSuggestion] Raw response: {raw_response}")
        # Fallback: return all courses with neutral scores
        return [
            {
                "courseId": c["courseId"],
                "courseName": c["courseName"],
                "relevanceScore": 50,
                "reason": "Unable to generate personalized recommendation. Please try again.",
            }
            for c in available_courses
        ]

    except Exception as e:
        print(f"[CourseSuggestion] Error: {e}")
        raise e
