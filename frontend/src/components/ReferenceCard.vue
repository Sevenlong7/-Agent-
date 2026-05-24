<template>
  <div class="reference-card" v-if="references.length">
    <div class="ref-header" @click="expanded = !expanded">
      <span>参考法条 ({{ references.length }}条)</span>
      <span class="arrow">{{ expanded ? '▾' : '▸' }}</span>
    </div>
    <div class="ref-list" v-if="expanded">
      <div class="ref-item" v-for="(ref, idx) in references" :key="idx">
        <div class="ref-source">{{ ref.source }}</div>
        <div class="ref-article" v-if="ref.article_number">{{ ref.article_number }}</div>
        <div class="ref-content">{{ ref.content }}</div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

defineProps<{
  references: Array<{
    source: string
    article_number: string
    content: string
  }>
}>()

const expanded = ref(false)
</script>

<style scoped>
.reference-card {
  margin-top: 12px;
  border: 1px solid #e8eaed;
  border-radius: 8px;
  background: #fafbfc;
}

.ref-header {
  padding: 8px 12px;
  cursor: pointer;
  font-size: 13px;
  color: #666;
  display: flex;
  justify-content: space-between;
}

.ref-list {
  border-top: 1px solid #e8eaed;
  padding: 8px 12px;
}

.ref-item {
  margin-bottom: 8px;
  font-size: 13px;
}

.ref-source {
  color: #1890ff;
  font-weight: 500;
}

.ref-article {
  color: #e67e22;
  margin: 2px 0;
}

.ref-content {
  color: #666;
  line-height: 1.6;
}
</style>
