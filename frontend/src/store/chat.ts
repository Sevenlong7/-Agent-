import { defineStore } from 'pinia'
import { ref } from 'vue'

export interface Message {
  role: 'user' | 'assistant'
  content: string
  references?: Array<{
    source: string
    article_number: string
    content: string
  }>
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<Message[]>([])
  const loading = ref(false)
  const sessionId = ref(
    localStorage.getItem('legal_session_id') || crypto.randomUUID()
  )

  function initSession() {
    localStorage.setItem('legal_session_id', sessionId.value)
  }

  function addMessage(msg: Message) {
    messages.value.push(msg)
  }

  function clearMessages() {
    messages.value = []
  }

  return { messages, loading, sessionId, initSession, addMessage, clearMessages }
})
