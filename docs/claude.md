# LorvenAI – Project Context for Claude / Copilot

## 🧠 Project Overview

LorvenAI is an AI-powered film previsualization platform.

Pipeline:

Script → Scene Extraction → Shot Planning → Visual Continuity Engine → Image Generation → Persistent Storage → UI playback

The system must generate **cinematic, consistent, character-stable images** across shots and scenes.

This is NOT a toy prompt generator — it is a structured AI production pipeline.

---

## 🎯 Core Engineering Goals

1. Maintain **visual continuity across shots**
2. Maintain **identity consistency for characters**
3. Preserve **environment + lighting continuity**
4. Support **reference images for characters and locations**
5. Persist all entities and outputs in database
6. Scale to large productions with many scenes

---

## 🏗️ Architecture Principles

### Service-Based Design

All logic lives in services, never in routes or UI.

Services include:

* ScriptProcessor
* SceneChainController
* AliasResolver
* ImageGenerator
* ContinuityEngine
* EntityRegistry

Routes should only orchestrate services.

---

### Persistent State Only

Never store runtime state in JSON files.

Everything must be stored in database:

* Scenes
* Shots
* Characters
* Visual anchors
* Generated images
* Reference images
* Prompts
* Continuity metadata

The database is the source of truth.

---

### Deterministic AI Pipelines

Prefer structured flows over ad-hoc prompts.

Bad:

* random prompt chains
* loose image calls
* manual context passing

Good:

* scene anchor creation
* explicit visual locks
* continuity enforcement
* entity registry

---

## 🧑‍🎬 Character Consistency Strategy

Characters must be resolved through:

1. Entity Registry
2. Canonical Name Mapping
3. Reference Image Store
4. Identity Lock Instructions

Never rely on names alone.

Always check:

* uploaded reference images
* canonical mapping
* visual locks

---

## 🎨 Image Generation Philosophy

Images must look like:

* real film stills
* natural lighting
* real skin texture
* physical materials
* cinematic framing

Avoid:

* illustration look
* CGI style
* cartoon shading
* inconsistent lighting

---

## 🔁 Continuity Engine Rules

Each scene must generate:

1. Scene Anchor (global visual state)
2. Sequential shot conditioning
3. Visual state extraction per shot
4. Reference preservation

Shot N must always consider:

* Scene anchor
* Previous shot
* Character reference images
* Costume state
* Lighting continuity

---

## 🧩 Prompt Engineering Rules

Prompts should:

* describe camera language
* describe environment physically
* describe lighting direction and type
* describe texture/materials
* end with realism enforcement

Prompts should NOT:

* be poetic
* be vague
* contain metaphors
* describe multiple frames
* mention storyboard layouts

Each prompt = ONE photograph.

---

## 🗄️ Database Philosophy

Database must support:

* scene graph structure
* entity linking
* reference image paths
* shot sequence continuity
* prompt history
* visual state storage

Future scaling assumes:

* multi-project support
* versioning
* team collaboration
* asset reuse

---

## 🧠 Claude Behavior Expectations

Claude should act as:

* Senior AI architect
* Backend system designer
* Pipeline reliability engineer
* Not just a code autocomplete tool

Claude should:

* prefer structured solutions
* suggest scalable designs
* maintain continuity logic
* avoid hacks or temporary fixes
* warn about breaking persistence

---

## 🚀 Long-Term Vision

LorvenAI should evolve into:

* AI storyboarding engine
* virtual production previsualization tool
* shot continuity simulator
* film planning assistant

Every feature should move the system toward:

**Hollywood-scale reliability, not demo-level functionality.**

---

## 🧾 Current Tech Stack Direction

Backend: FastAPI
AI text: Gemini Flash or equivalent
Image: diffusion-based stack with reference conditioning
Database: relational or document DB (must persist graph-like data)
Storage: object storage for images

---

## 📌 Development Priority Order

1. Entity registry + DB schema
2. Scene/shot persistence model
3. Continuity engine reliability
4. Reference image conditioning
5. Stable image generation pipeline
6. UI rendering & playback tools

---

## 🧠 Final Rule

When unsure between:

* quick hack vs stable architecture

Always choose:

**stable architecture**
