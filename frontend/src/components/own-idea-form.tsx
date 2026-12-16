import { useMutation, useQueryClient } from "@tanstack/react-query"
import { ChevronDown } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { ideasApi } from "@/lib/api"

const EMPTY = { title: "", what: "", who: "", problem: "" }

/** Type in an idea of your own; it gets the same search and review as a generated one. */
export function OwnIdeaForm() {
  const client = useQueryClient()
  const [open, setOpen] = useState(false)
  const [idea, setIdea] = useState(EMPTY)
  const set = (key: keyof typeof EMPTY) => (e: { target: { value: string } }) =>
    setIdea((i) => ({ ...i, [key]: e.target.value }))
  const add = useMutation({
    mutationFn: () => ideasApi.add(idea),
    onSuccess: () => {
      setIdea(EMPTY)
      setOpen(false)
      client.invalidateQueries({ queryKey: ["ideas"] })
    },
  })
  const ready = idea.title.trim() !== "" && idea.what.trim() !== ""

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="pt-3">
      <CollapsibleTrigger asChild>
        <Button variant="outline" size="sm" className="group">
          Check an idea of your own
          <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <form
          className="mt-3 flex flex-col gap-3 border border-foreground bg-card p-3.5 lg:max-w-3xl"
          onSubmit={(e) => {
            e.preventDefault()
            if (ready) add.mutate()
          }}
        >
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="own-title">Name</Label>
            <Input id="own-title" value={idea.title} onChange={set("title")} maxLength={120} required />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="own-what">What it is</Label>
            <Textarea
              id="own-what"
              value={idea.what}
              onChange={set("what")}
              maxLength={600}
              rows={3}
              required
              placeholder="What it does, concretely, in a sentence or two."
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="own-who">Who it is for (optional)</Label>
            <Input id="own-who" value={idea.who} onChange={set("who")} maxLength={200} />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="own-problem">The problem it solves (optional)</Label>
            <Textarea id="own-problem" value={idea.problem} onChange={set("problem")} maxLength={400} rows={2} />
          </div>
          <p className="text-xs text-muted-foreground">
            Keywords from what you write are searched on Hacker News and GitHub, and the reviewer
            searches the web, so those services see them. You get back what already exists, the
            strongest objection and the cheapest test. It never says an idea is new, only what was
            and was not found.
          </p>
          <div className="flex items-center gap-3">
            <Button type="submit" size="sm" disabled={!ready || add.isPending}>
              Check it
            </Button>
            {add.isError && <p className="text-xs text-destructive">{add.error.message}</p>}
          </div>
        </form>
      </CollapsibleContent>
    </Collapsible>
  )
}
