// Browser-only stand-in for the real router + handlers.
// Profiles are invented. Field names mirror graph/schemas.py RoutingDecision.
const PROFILES = [
  {id: 'A1', name: 'Ava Morgan', focus: 'Trustworthy AI and human-centered machine learning',
   topics: ['trustworthy', 'trust', 'fairness', 'explainab', 'interpretab', 'human', 'responsible', 'safety'],
   approach: 'Studies how people understand and rely on AI systems, and how to evaluate that reliance.',
   papers: 38, recent: ['Measuring over-reliance on model explanations', 'User studies for calibrated trust'], coauthors: ['Leo Park']},
  {id: 'A2', name: 'Eli Morgan', focus: 'Optimization and learning theory',
   topics: ['optimization', 'theory', 'convex', 'generalization', 'learning theory'],
   approach: 'Proves convergence and generalization bounds for training algorithms.',
   papers: 21, recent: ['Sharpness and generalization in small networks', 'Adaptive step sizes without tuning'], coauthors: ['Omar Reed']},
  {id: 'A3', name: 'Leo Park', focus: 'Computer vision for healthcare',
   topics: ['vision', 'image', 'imaging', 'medical', 'health', 'clinical', 'radiology', 'trust'],
   approach: 'Builds visual models for medical images and tests them inside clinical workflows.',
   papers: 44, recent: ['Label-efficient chest X-ray triage', 'Where radiologists disagree with models'], coauthors: ['Ava Morgan']},
  {id: 'A4', name: 'Nina Solis', focus: 'Robotics and embodied learning',
   topics: ['robot', 'embodied', 'reinforcement', 'control', 'manipulation', 'safety'],
   approach: 'Designs learning methods for robots that act in changing environments.',
   papers: 29, recent: ['Sim-to-real grasping with few demos', 'Safe exploration for mobile robots'], coauthors: []},
  {id: 'A5', name: 'Omar Reed', focus: 'Graph learning and scientific discovery',
   topics: ['graph', 'knowledge graph', 'scientific', 'discovery', 'molecule', 'network'],
   approach: 'Connects scientific entities with graph models to suggest new questions.',
   papers: 33, recent: ['Link prediction for drug repurposing', 'Citation graphs as research maps'], coauthors: ['Eli Morgan']},
];

const ORDINALS = ['first', 'second', 'third', 'fourth', 'fifth'];
const session = {lastList: [], pending: null};

function resetSession() {
  session.lastList = [];
  session.pending = null;
}

function byName(name) {
  return PROFILES.find((p) => p.name === name);
}

function ordinalIndex(q) {
  const word = q.match(/\b(first|second|third|fourth|fifth)\b/);
  if (word) return ORDINALS.indexOf(word[1]);
  const num = q.match(/^\s*#?([1-5])\b|\b(?:number|no\.?|#)\s*([1-5])\b/);
  if (num) return Number(num[1] || num[2]) - 1;
  return -1;
}

// Returns {routing, handler, fastPath, reply}
function respond(message) {
  const q = message.toLowerCase();

  // 1. Pending clarification: a numbered pick is resolved from session state, no LLM call.
  if (session.pending) {
    const idx = ordinalIndex(q);
    const picked = idx >= 0 ? session.pending.candidates[idx]
      : session.pending.candidates.find((p) => q.includes(p.name.toLowerCase()) || q.includes(p.name.split(' ')[0].toLowerCase()));
    if (picked) {
      const original = session.pending.question;
      session.pending = null;
      session.lastList = [picked.name];
      return {
        fastPath: true,
        handler: 'factual_handler',
        routing: {
          resolved_query: original.replace(/\bmorgan\b/i, picked.name),
          task_type: 'FACTUAL_QUERY',
          entities: {authors: [{name: picked.name, author_id: picked.id, confidence: 1}]},
          query_shape: 'single_lookup',
        },
        reply: {type: 'profile', profile: picked},
      };
    }
    session.pending = null;
  }

  // 2. Explicit full names.
  const named = PROFILES.filter((p) => q.includes(p.name.toLowerCase()));
  // 3. Surname only, possibly ambiguous.
  const surnameHits = named.length ? [] : PROFILES.filter((p) => new RegExp(`\\b${p.name.split(' ')[1].toLowerCase()}\\b`).test(q));
  // 4. References like "the first one".
  const ordIdx = ordinalIndex(q);
  const referenced = !named.length && !surnameHits.length && ordIdx >= 0 && session.lastList[ordIdx] ? byName(session.lastList[ordIdx]) : null;

  if (named.length >= 2) {
    const pair = named.slice(0, 2);
    session.lastList = pair.map((p) => p.name);
    return {
      handler: 'analysis_handler',
      routing: {
        resolved_query: message,
        task_type: 'ANALYSIS',
        entities: {authors: pair.map((p) => ({name: p.name, author_id: p.id, confidence: 0.97}))},
        suggested_tools: ['compare_scholars'],
        routing_confidence: 'high',
      },
      reply: {type: 'compare', pair},
    };
  }

  if (surnameHits.length > 1) {
    session.pending = {question: message, candidates: surnameHits};
    return {
      handler: 'clarification_handler',
      routing: {
        resolved_query: message,
        task_type: 'CLARIFICATION_NEEDED',
        ambiguity_reason: 'multiple_author_candidates',
        entities: {authors: [{name: surnameHits[0].name.split(' ')[1], confidence: 0.4, candidates: surnameHits.map((p) => p.name)}]},
        routing_confidence: 'high',
      },
      reply: {type: 'clarify', candidates: surnameHits},
    };
  }

  const single = named[0] || surnameHits[0] || referenced;
  if (single) {
    const phrase = referenced ? (q.match(/the (first|second|third|fourth|fifth)( one)?/) || [ORDINALS[ordIdx]])[0] : null;
    session.lastList = [single.name];
    return {
      handler: 'factual_handler',
      routing: {
        resolved_query: referenced ? message.replace(new RegExp(phrase, 'i'), single.name) : message,
        task_type: 'FACTUAL_QUERY',
        has_coreference: Boolean(referenced),
        entities: {authors: [{name: single.name, author_id: single.id, confidence: referenced ? 0.95 : 0.98, ...(referenced ? {original_expression: phrase} : {})}]},
        query_shape: 'single_lookup',
        routing_confidence: 'high',
      },
      reply: {type: 'profile', profile: single},
    };
  }

  if (ordIdx >= 0) {
    return {
      handler: 'clarification_handler',
      routing: {resolved_query: message, task_type: 'CLARIFICATION_NEEDED', ambiguity_reason: 'missing_context', routing_confidence: 'high'},
      reply: {type: 'text', text: 'Which list do you mean? Ask about a topic first, then refer to a result by its number.'},
    };
  }

  const scored = PROFILES.map((p) => ({p, score: p.topics.filter((t) => q.includes(t)).length})).filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score);
  if (scored.length) {
    const hits = scored.slice(0, 3).map((x) => x.p);
    session.lastList = hits.map((p) => p.name);
    const found = [...new Set(hits.flatMap((p) => p.topics.filter((t) => q.includes(t))))];
    const topics = found.filter((t) => !found.some((o) => o !== t && o.includes(t)));
    return {
      handler: 'semantic_handler',
      routing: {
        resolved_query: message,
        task_type: 'SEMANTIC_SEARCH',
        entities: {topics},
        suggested_tools: ['vector_search'],
        routing_confidence: 'high',
      },
      reply: {type: 'list', hits},
    };
  }

  return {
    handler: 'clarification_handler',
    routing: {resolved_query: message, task_type: 'CLARIFICATION_NEEDED', ambiguity_reason: 'vague_topic', routing_confidence: 'medium'},
    reply: {type: 'text', text: 'I couldn’t match that to a topic in this preview. Try trustworthy AI, medical imaging, robotics, graph learning or optimization.'},
  };
}
