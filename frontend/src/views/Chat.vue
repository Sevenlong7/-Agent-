<template>
  <div class="chat-container">
    <div class="chat-header">
      <h2>法律咨询智能助手</h2>
      <p class="disclaimer">AI 建议仅供参考，不构成正式法律意见</p>
    </div>
    <div class="chat-messages" ref="messagesContainer">
      <div
        v-for="(msg, idx) in messages"
        :key="idx"
        :class="['message', msg.role]"
      >
        <div class="message-content" v-html="msg.content"></div>
      </div>
      <div v-if="loading" class="message assistant">
        <div class="typing-indicator">
          <span></span><span></span><span></span>
        </div>
      </div>
    </div>
    <div class="chat-input">
      <n-input
        v-model:value="inputText"
        type="textarea"
        placeholder="请输入您的法律问题..."
        :autosize="{ minRows: 1, maxRows: 4 }"
        @keydown.enter.prevent="sendMessage"
      />
      <n-button type="primary" @click="sendMessage" :disabled="loading">
        发送
      </n-button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, nextTick, onMounted } from 'vue'
import { NInput, NButton } from 'naive-ui'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

const messages = ref<Message[]>([])
const inputText = ref('')
const loading = ref(false)
const messagesContainer = ref<HTMLElement>()
const sessionId = ref<string>(crypto.randomUUID())

onMounted(() => {
  const stored = localStorage.getItem('legal_session_id')
  if (stored) {
    sessionId.value = stored
  } else {
    localStorage.setItem('legal_session_id', sessionId.value)
  }
})

function scrollToBottom() {
  nextTick(() => {
    if (messagesContainer.value) {
      messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
    }
  })
}

async function sendMessage() {
  const text = inputText.value.trim()
  if (!text || loading.value) return

  messages.value.push({ role: 'user', content: text })
  inputText.value = ''
  loading.value = true
  scrollToBottom()

  messages.value.push({ role: 'assistant', content: '' })

  try {
    const response = await fetch('/api/v1/chat/send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        session_id: sessionId.value,
      }),
    })

    const reader = response.body?.getReader()
    const decoder = new TextDecoder()
    if (!reader) return

    let buffer = ''
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''
      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = JSON.parse(line.slice(6))
          if (data.token) {
            const lastMsg = messages.value[messages.value.length - 1]
            lastMsg.content += data.token
          }
        }
      }
      scrollToBottom()
    }
  } catch (err) {
    const lastMsg = messages.value[messages.value.length - 1]
    lastMsg.content = '抱歉，请求失败，请稍后重试。'
  } finally {
    loading.value = false
    scrollToBottom()
  }
}
</script>

<style scoped>
.chat-container {
  max-width: 800px;
  margin: 0 auto;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: #f5f7fa;
}

.chat-header {
  padding: 16px 20px;
  background: #fff;
  border-bottom: 1px solid #e8eaed;
  text-align: center;
}

.chat-header h2 {
  margin: 0;
  font-size: 18px;
  color: #1a1a2e;
}

.disclaimer {
  margin: 4px 0 0;
  font-size: 12px;
  color: #999;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
}

.message {
  margin-bottom: 16px;
  max-width: 85%;
}

.message.user {
  margin-left: auto;
}

.message.user .message-content {
  background: #1890ff;
  color: #fff;
  border-radius: 12px 12px 4px 12px;
  padding: 10px 16px;
}

.message.assistant .message-content {
  background: #fff;
  border-radius: 12px 12px 12px 4px;
  padding: 10px 16px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.06);
  line-height: 1.7;
}

.chat-input {
  padding: 12px 20px;
  background: #fff;
  border-top: 1px solid #e8eaed;
  display: flex;
  gap: 10px;
  align-items: flex-end;
}

.chat-input :deep(.n-input) {
  flex: 1;
}

.typing-indicator {
  display: flex;
  gap: 4px;
  padding: 8px 0;
}

.typing-indicator span {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #ccc;
  animation: typing 1.4s infinite ease-in-out both;
}

.typing-indicator span:nth-child(1) { animation-delay: 0s; }
.typing-indicator span:nth-child(2) { animation-delay: 0.16s; }
.typing-indicator span:nth-child(3) { animation-delay: 0.32s; }

@keyframes typing {
  0%, 80%, 100% { transform: scale(0.6); }
  40% { transform: scale(1); }
}
</style>
