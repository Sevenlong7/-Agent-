const BASE = '/api/v1'

export async function fetchHistory(sessionId: string, page = 1) {
  const res = await fetch(`${BASE}/chat/history/${sessionId}?page=${page}&size=20`)
  return res.json()
}

export async function deleteHistory(sessionId: string) {
  const res = await fetch(`${BASE}/chat/history/${sessionId}`, { method: 'DELETE' })
  return res.json()
}

export async function submitFeedback(
  sessionId: string,
  messageIndex: number,
  rating: 'up' | 'down',
  comment = ''
) {
  const res = await fetch(`${BASE}/chat/feedback?session_id=${sessionId}&message_index=${messageIndex}&rating=${rating}&comment=${comment}`, {
    method: 'POST',
  })
  return res.json()
}
