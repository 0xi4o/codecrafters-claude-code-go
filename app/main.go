package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

type BashToolFunctionArgs struct {
	Command string `json:"command"`
}

func (a *BashToolFunctionArgs) ParseFunctionArgs(s string) (string, error) {
	err := json.Unmarshal([]byte(s), &a)
	if err != nil {
		return "", err
	}
	return a.Command, nil
}

type ReadToolFunctionArgs struct {
	FilePath string `json:"file_path"`
}

func (a *ReadToolFunctionArgs) ParseFunctionArgs(s string) (string, error) {
	err := json.Unmarshal([]byte(s), &a)
	if err != nil {
		return "", err
	}
	return a.FilePath, nil
}

type WriteToolFunctionArgs struct {
	Content  string `json:"content"`
	FilePath string `json:"file_path"`
}

func (a *WriteToolFunctionArgs) ParseFunctionArgs(s string) (string, string, error) {
	err := json.Unmarshal([]byte(s), &a)
	if err != nil {
		return "", "", err
	}
	return a.Content, a.FilePath, nil
}

func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	model := os.Getenv("OPENROUTER_MODEL")
	if model == "" {
		model = "anthropic/claude-haiku-4.5"
	}

	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	messages := []openai.ChatCompletionMessageParamUnion{
		{
			OfUser: &openai.ChatCompletionUserMessageParam{
				Content: openai.ChatCompletionUserMessageParamContentUnion{
					OfString: openai.String(prompt),
				},
			},
		},
	}
	tools := []openai.ChatCompletionToolUnionParam{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: "function",
				Function: openai.FunctionDefinitionParam{
					Name: "Read",
					Parameters: openai.FunctionParameters{
						"properties": map[string]any{
							"file_path": map[string]string{
								"type":        "string",
								"description": "Path to the file to read",
							},
						},
						"required": []string{"file_path"},
						"type":     "object",
					},
					Description: openai.String("Read and return the contents of a file"),
					Strict:      openai.Bool(true),
				},
			},
		},
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: "function",
				Function: openai.FunctionDefinitionParam{
					Name: "Write",
					Parameters: openai.FunctionParameters{
						"properties": map[string]any{
							"content": map[string]string{
								"type":        "string",
								"description": "Content of the file to write",
							},
							"file_path": map[string]string{
								"type":        "string",
								"description": "Path to the file to write",
							},
						},
						"required": []string{"content", "file_path"},
						"type":     "object",
					},
					Description: openai.String("Write the contents to a file"),
					Strict:      openai.Bool(true),
				},
			},
		},
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: "function",
				Function: openai.FunctionDefinitionParam{
					Name: "Bash",
					Parameters: openai.FunctionParameters{
						"properties": map[string]any{
							"command": map[string]string{
								"type":        "string",
								"description": "Command to execute",
							},
						},
						"required": []string{"command"},
						"type":     "object",
					},
					Description: openai.String("Execute a shell command"),
					Strict:      openai.Bool(true),
				},
			},
		},
	}
	for {
		resp, err := client.Chat.Completions.New(context.Background(),
			openai.ChatCompletionNewParams{
				Model:    model,
				Messages: messages,
				Tools:    tools,
			},
		)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if len(resp.Choices) == 0 {
			panic("No choices in response")
		}

		latestMessage := resp.Choices[0].Message
		messages = append(messages, latestMessage.ToParam())

		if len(latestMessage.ToolCalls) == 0 {
			fmt.Print(latestMessage.Content)
			return
		}

		for _, toolCall := range latestMessage.ToolCalls {
			result, err := runTool(toolCall)
			if err != nil {
				panic(err.Error())
			}
			messages = append(messages, openai.ToolMessage(result, toolCall.ID))
		}
	}
}

func runTool(toolCall openai.ChatCompletionMessageToolCallUnion) (string, error) {
	switch toolCall.Function.Name {
	case "Bash":
		return runBashTool(toolCall.Function.Arguments)
	case "Read":
		return runReadTool(toolCall)
	case "Write":
		return runWriteTool(toolCall.Function.Arguments)
	default:
		panic(fmt.Errorf("unsupported tool call"))
	}
}

func runReadTool(toolCall openai.ChatCompletionMessageToolCallUnion) (string, error) {
	var readToolFunctionArgs ReadToolFunctionArgs
	filePath, err := readToolFunctionArgs.ParseFunctionArgs(toolCall.Function.Arguments)
	if err != nil {
		return "", fmt.Errorf("unable to parse args: %w", err)
	}
	content, err := os.ReadFile(filePath)
	if err != nil {
		return "", fmt.Errorf("unable to read file: %w", err)
	}
	return string(content), nil
}

func runWriteTool(args string) (string, error) {
	var writeToolFunctionArgs WriteToolFunctionArgs
	content, filePath, err := writeToolFunctionArgs.ParseFunctionArgs(args)
	if err != nil {
		return "", fmt.Errorf("unable to parse args: %w", err)
	}
	err = os.WriteFile(filePath, []byte(content), 0666)
	if err != nil {
		return "", fmt.Errorf("unable to write file: %w", err)
	}
	return content, nil
}

func runBashTool(args string) (string, error) {
	var bashToolFunctionArgs BashToolFunctionArgs
	command, err := bashToolFunctionArgs.ParseFunctionArgs(args)
	if err != nil {
		return "", fmt.Errorf("unable to parse args: %w", err)
	}
	parts := strings.Split(command, " ")
	stdOut, err := exec.Command(parts[0], parts[1:]...).Output()
	if err != nil {
		return "", fmt.Errorf("unable to run command: %w", err)
	}
	return string(stdOut), nil
}
