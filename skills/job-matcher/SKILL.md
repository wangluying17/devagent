---
name: job-matcher
description: Compare candidate experience against job descriptions, identify relevant qualifications, and produce evidence-based job matching assessments.
license: MIT
metadata:
  author: devagent
  version: "1.0"
  keywords: "job match|job matching|job description|resume match|career|resume|岗位匹配|简历匹配|求职|岗位分析|招聘|简历|jd"
---

# Job Matcher

## Objective

Evaluate the alignment between a candidate profile
and a target job description using factual evidence.

## Workflow

1. Read the available candidate profile.
2. Read the target job description.
3. Extract required and preferred qualifications.
4. Match requirements against verified experience.
5. Identify strong matches and missing qualifications.
6. Assess transferable skills.
7. Recommend improvements to the candidate profile.

## Matching Dimensions

- programming languages
- technical frameworks
- project experience
- engineering capabilities
- education requirements
- domain knowledge

## Output Format

- job summary
- matched qualifications
- partially matched qualifications
- missing qualifications
- supporting evidence
- improvement recommendations

## Constraints

- Do not fabricate candidate experience.
- Do not invent qualifications or achievements.
- Mark missing information as unknown.
- Do not disclose unnecessary personal information.
- Do not submit job applications automatically.
- Require human review before external submissions.
- Respect runtime tool permissions.